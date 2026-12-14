# Julia installs a handler with `enter` and removes handlers with `leave`.
# Before lifting, `prepare_handlers!` converts the remaining exception-handling
# operations into a form the control-flow lifts can represent.
#
# Each `phic` gets a cell at function entry so its storage lasts for the whole
# call. The `phic` becomes a `cell_get` and each of its upsilons becomes a
# `cell_set` at the original write site.
#
# When a catch exits an enclosing `try`, Julia may emit `leave %outer` followed
# by `pop_exception %inner`. For example, the return here exits both scopes.
#
#     try
#         try
#             ...
#         catch
#             return x
#         end
#     catch
#         ...
#     end
#
# Lifting the sequence as written would put the pop outside the inner catch.
# Move the pop before the leave on every incoming path. These operations
# commute because one removes a handler and the other restores the exception
# stack. Intervening operations could inspect the stack or
# throw past the outer handler, so the lift rejects such cases. It also
# rejects pops reachable on a normal path (`check_pops`).

function julia_enters(ir::IR, cfg::Op)
    enters = Set{Op}()
    for r in regions(ir, cfg)
        t = terminator(ir, r)
        t !== nothing && ir.op_kind[t.id] == K_JL_ENTER && push!(enters, t)
    end
    return enters
end

# Pair each `leave` with the handlers it removes, in block order.
function julia_leaves(ir::IR, cfg::Op)
    leaves = Pair{Op, Vector{Op}}[]
    for r in regions(ir, cfg), op in ops(ir, r)
        ir.op_kind[op.id] == K_JL_LEAVE && push!(leaves, op => left_enters(ir, op))
    end
    return leaves
end

# `nothing` in a `leave`, either literal or a separate statement, stands for
# an `enter` that the optimizer removed.
function left_enters(ir::IR, op::Op)
    out = Op[]
    for o in words(ir, op)
        if isliteral(o) && literal(ir, o) === nothing
            continue
        elseif isvalue(o)
            d = ir.val_def[value(o).id]
            if d > 0 && ir.op_kind[d] == K_JL_ENTER
                push!(out, Op(d))
                continue
            elseif d > 0 && ir.op_kind[d] == K_JL_VALUE && is_nothing(ir, words(ir, Op(d))[1])
                continue
            end
        end
        throw(LiftError(ir, :exceptions, "a leave names $(unpack(ir, o)), which is not an enter", op))
    end
    return out
end

is_nothing(ir::IR, o::Operand) = isliteral(o) && literal(ir, o) === nothing

# Julia reaches a handler through a block of its own. Only the normal edge of
# an enter can supply ordinary phi inputs.
function handler_problem(ir::IR, op::Op)
    length(words(ir, op)) <= 1 || return "an enter takes at most one scope operand"
    es = edges(ir, op)
    length(es) == 2 && !all(isabsent, edge_words(ir, es[2])) &&
        return "the handler edge of an enter cannot carry values to Julia IR"
    return nothing
end

# Julia assigns each upsilon to one phic. A second phic would read uninitialized
# storage, even if Julia's verifier accepts it. The lift needs this map to place
# the writes. Verification and export use the same table for lifted cells (value
# operands) and raw upsilons (tokens).
function record_read!(reads::Dict{Operand, Op}, ir::IR, op::Op)
    if ir.op_kind[op.id] == K_CELL_GET
        c = words(ir, op)[1]
        first = get!(reads, c, op)
        first == op || return "cell $(value(c)) is read twice, by $first and $op: " *
                              "Julia IR has one phic per cell"
    else
        for o in words(ir, op)
            u = token(o)
            isalive(ir, u) && kind(ir, u) == K_JL_UPSILON ||
                return "phic token $u must name a julia.upsilon"
            haskey(reads, o) && return "upsilon $u is already listed by phic $(reads[o])"
            reads[o] = op
        end
    end
    return nothing
end

# Always check where `pop_exception` runs. After conversion, the consumer
# supplies the remaining rules. For Julia IR, check operands, handler edges,
# loop types and branch conditions here. In particular, literal-field rules
# belong to the Julia layer. A kind check would also restrict placement
# during `form_ifelse!`.
function layer_problems(info::JuliaInfo, ir::IR)
    out = Pair{Op, String}[]
    julia_rules = info.rules === nothing
    julia_rules || append!(out, layer_problems(info.rules, ir))
    doms = Dict{Op, Dict{Region, Region}}()
    # Cache whether Julia accepts each binding in value positions. Check
    # `leave` separately because its operands refer to handlers.
    refused = julia_rules ? Bool[!value_binding(g, info.valid_worlds) for g in ir.bindings] :
                            Bool[]
    any_refused = any(refused)
    reads = Dict{Operand, Op}()
    walk(ir) do op
        k = ir.op_kind[op.id]
        if julia_rules && has_literal_fields(k)
            problem = field_problem(ir, op)
            problem === nothing || push!(out, op => problem)
        elseif julia_rules && (any_refused || k == K_JL_LEAVE)
            binding_problems!(out, ir, op, refused)
        end
        julia_rules && operand_problems!(out, ir, op)
        if julia_rules && (k == K_CELL_GET || k == K_JL_PHIC)
            problem = record_read!(reads, ir, op)
            problem === nothing || push!(out, op => problem)
        elseif julia_rules && k == K_JL_UPSILON
            length(words(ir, op)) <= 1 || push!(out, op => "an upsilon writes at most one value")
        elseif julia_rules && k == K_JL_ENTER
            problem = handler_problem(ir, op)
            problem === nothing || push!(out, op => problem)
        end
        if k == K_JL_POP_EXCEPTION
            foreach(m -> push!(out, op => m), pop_problems(ir, op, doms))
        elseif k == K_SCF_FOR && julia_rules
            foreach(m -> push!(out, op => m), for_problems(ir, op))
        elseif julia_rules &&
               (k == K_IF || k == K_CONDBR || k == K_SCF_CONDITION || k == K_JL_CHECK_BOOL)
            foreach(m -> push!(out, op => m), condition_problems(ir, op))
        end
    end
    return out
end

# Julia emits an upsilon as a store. Only phic tokens can refer to it.
function is_upsilon(ir::IR, v::Value)
    d = ir.val_def[v.id]
    return d > 0 && ir.op_kind[d] == K_JL_UPSILON
end

function operand_problems!(out::Vector{Pair{Op, String}}, ir::IR, op::Op)
    for (i, o) in enumerate(all_words(ir, op))
        if isvalue(o) && is_upsilon(ir, value(o))
            push!(out, op => "operand $i uses the result of an upsilon as a value")
        end
        # An absent input represents a missing phi edge. Explicit edge arguments
        # are always transfers. For other operands, consult the operation kind.
        isabsent(o) && i <= ir.op_nown[op.id] && !transfer_input(ir, op, i) || continue
        r = role_of(kindinfo(ir.op_kind[op.id]), i)
        push!(out, op => "operand $i (`$(r.name)`) is absent: in Julia IR only what a " *
                         "transfer passes to a slot can be undefined")
    end
end

"""
    prepare_handlers!(ir, cfg) -> Union{Handlers, Nothing}

Convert exception handling in `cfg` to the form used by the control-flow
lifts and extract its handlers with `take_handlers!`. Throw a `LiftError`
if the conversion cannot preserve the original behavior.
"""
function prepare_handlers!(ir::IR, cfg::Op)
    enters, leaves = julia_enters(ir, cfg), julia_leaves(ir, cfg)
    check_handlers(ir, cfg, enters, leaves)
    phics, upsilons, named = phics_and_upsilons(ir, cfg)
    hoist_pops_over_leaves!(ir, cfg, enters, leaves)
    phics_to_cells!(ir, cfg, phics, upsilons, named)
    return take_handlers!(ir, cfg, enters, leaves)
end

# Map each upsilon to at most one phic and reject uses of its SSA result.
function phics_and_upsilons(ir::IR, cfg::Op)
    phics = Op[]
    upsilons = Op[]
    for r in regions(ir, cfg), op in ops(ir, r)
        k = ir.op_kind[op.id]
        k == K_JL_PHIC && push!(phics, op)
        k == K_JL_UPSILON && push!(upsilons, op)
    end
    named = Dict{Operand, Op}()
    for p in phics
        problem = record_read!(named, ir, p)
        problem === nothing || throw(LiftError(ir, :exceptions, problem, p))
    end
    for u in upsilons
        used_in(ir, cfg, only(results(ir, u))) &&
            throw(LiftError(ir, :exceptions, "the value of an upsilon is used", u))
    end
    return phics, upsilons, named
end

function phics_to_cells!(ir::IR, cfg::Op, phics, upsilons, named)
    info = julia_info(ir)
    cells = Dict{Op, Value}()
    for p in phics
        v = only(results(ir, p))
        T = ir.val_type[v.id]
        cells[p] = value!(Builder(ir, before(cfg); loc = ir.op_loc[p.id]), K_CELL;
                          type = Cell{T})
        # Keep the phic's value ID. Julia's flags for phics and upsilons give
        # no guarantees about the effects of cell accesses.
        g = emit!(Builder(ir, before(p); loc = ir.op_loc[p.id]), K_CELL_GET, Any[cells[p]],
                  Any[T])
        swap_bindings!(ir, completion(p), (1,), completion(g), (1,))
        discard!(ir, p)
    end
    for u in upsilons
        v = only(results(ir, u))
        p = get(named, encode!(ir, Token(u)), nothing)
        if p !== nothing
            s = emit!(Builder(ir, before(u); loc = ir.op_loc[u.id]), K_CELL_SET,
                      Any[cells[p], words(ir, u)...])
            info.stmt_type[s] = value_type_of(info, ir, v)
        end
        # Discard writes that no phic reads.
        discard!(ir, u)
    end
end

value_type_of(info::JuliaInfo, ir::IR, v::Value) = something(info.lattice[v], ir.val_type[v.id])

# Move leading pops of deeper handlers before the final `leave` in each
# predecessor. All predecessors must branch here immediately after a `leave`.
# Skip intervening `nothing` statements and copy the pops after the first move.
function hoist_pops_over_leaves!(ir::IR, cfg::Op, enters::Set{Op}, leaves)
    removed = removals(ir, leaves)
    changed = true
    while changed
        changed = false
        stacks = handler_stacks(ir, cfg, enters, removed)
        g = CFGBlocks(ir, cfg)
        enter_depth = Dict{Op, Int}()
        preds = Dict{Region, Vector{Region}}()
        handler_blocks = Set{Region}()
        for (r, s) in stacks
            t = terminator(ir, r)
            t === nothing && continue
            if ir.op_kind[t.id] == K_JL_ENTER
                enter_depth[t] = length(s)
                es = edges(ir, t)
                length(es) == 2 && push!(handler_blocks, entry_region(target(ir, es[2])))
            end
            for d in g.succs[g.index[r]]
                push!(get!(Vector{Region}, preds, g.blocks[d]), r)
            end
        end
        for (P, s) in stacks
            srcs = get(preds, P, Region[])
            (isempty(srcs) || P in handler_blocks) && continue
            depth = length(s)
            pops = Op[]
            for op in ops(ir, P)
                k = ir.op_kind[op.id]
                if k == K_JL_POP_EXCEPTION
                    # Keep the original order. Two pops do not commute.
                    h = token(only(words(ir, op)))
                    get(enter_depth, h, depth) > depth || break
                    push!(pops, op)
                elseif !(k == K_JL_VALUE && is_nothing(ir, words(ir, op)[1]))
                    break
                end
            end
            isempty(pops) && continue
            any(p -> any(v -> used_in(ir, cfg, v), results(ir, p)), pops) && continue
            all(srcs) do src
                t = terminator(ir, src)
                t !== nothing && ir.op_kind[t.id] == K_BR || return false
                l = prev_op(ir, t)
                l !== nothing && ir.op_kind[l.id] == K_JL_LEAVE
            end || continue
            for (j, src) in enumerate(srcs)
                leave = prev_op(ir, terminator(ir, src))
                for p in pops
                    if j == 1
                        move!(ir, p, before(leave))
                    else
                        q = emit!(Builder(ir, before(leave); loc = ir.op_loc[p.id]),
                                  K_JL_POP_EXCEPTION, Any[only(words(ir, p))],
                                  Any[type(ir, v) for v in results(ir, p)];
                                  flags = ir.op_flags[p.id])
                        info = julia_info(ir)
                        foreach((a, b) -> (info.lattice[b] = info.lattice[a]), results(ir, p), results(ir, q))
                    end
                end
            end
            changed = true
        end
    end
end
