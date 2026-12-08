# Exception handling for the lifts: the Julia side. Julia's `enter` installs a handler and
# `leave` removes handlers, which is what src/structurize/exceptions.jl is told
# (`julia_enters`, `julia_leaves`); before a lift, `prepare_handlers!` turns what the
# structural lift does not model into what it does:
#
# - each `phic` becomes a `cell_get` of a cell of its own, declared at the start of the
#   function body (it executes once, as Julia keeps a phic's storage for the whole
#   call), and each upsilon it names a `cell_set` of that cell where the upsilon was;
# - a `pop_exception` that opens a block reached only through `leave`s of outer trys
#   moves before those leaves, into the catch whose exception it pops. Julia leaves an
#   enclosing try and then pops when a catch exits past it (`try; try ... catch;
#   return x; end ... end`: `leave %outer`, then `pop_exception %inner`); the pop would
#   follow the outer try, where the inner one does not precede it. A leave removes a
#   handler and a pop restores the exception stack, so the two commute. A pop that
#   follows other operations after such a leave is not moved (they may read the
#   exception stack, or throw past the outer handler): the lift refuses it, as it does a
#   pop that a normal path reaches too (`check_pops`).

# The enters that end blocks of `cfg`.
function julia_enters(ir::IR, cfg::Op)
    enters = Set{Op}()
    for r in regions(ir, cfg)
        t = terminator(ir, r)
        t !== nothing && ir.op_kind[t.id] == K_JL_ENTER && push!(enters, t)
    end
    return enters
end

# The leaves of `cfg`, each with the enters whose handlers it removes, in the order of the
# blocks.
function julia_leaves(ir::IR, cfg::Op)
    leaves = Pair{Op, Vector{Op}}[]
    for r in regions(ir, cfg), op in ops(ir, r)
        ir.op_kind[op.id] == K_JL_LEAVE && push!(leaves, op => left_enters(ir, op))
    end
    return leaves
end

# A `leave` names the enters whose handlers it removes; `nothing`, written out or as a
# statement, stands for one the optimizer removed.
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

# What the Julia layer checks that no kind check can: where each `pop_exception` runs;
# and, unless a consumer converted the IR to its types (then the consumer's rules say
# that), what a counted loop counts in and that branch conditions are `Bool`s.
function layer_problems(info::JuliaInfo, ir::IR)
    out = Pair{Op, String}[]
    julia_rules = info.rules === nothing
    julia_rules || append!(out, layer_problems(info.rules, ir))
    doms = Dict{Op, Dict{Region, Region}}()
    walk(ir) do op
        k = ir.op_kind[op.id]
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

# The `try` takes the enter's statement type and call info.
function adopt_handler!(info::JuliaInfo, ir::IR, from::Op, to::Op)
    v = only(results(ir, from))
    info.stmt_type[to] = something(info.lattice[v], ir.val_type[v.id])
    info.info[to] = info.info[from]
end

"""
    prepare_handlers!(ir, cfg) -> Union{Handlers, Nothing}

Bring the exception handling of `cfg` into the form the lifts take (see the top of
src/julia/exceptions.jl), and take its handlers for them (`take_handlers!`). Throws a
`LiftError` for what that form cannot express.
"""
function prepare_handlers!(ir::IR, cfg::Op)
    enters, leaves = julia_enters(ir, cfg), julia_leaves(ir, cfg)
    check_handlers(ir, cfg, enters, leaves)
    phics, upsilons, named = phics_and_upsilons(ir, cfg)
    hoist_pops_over_leaves!(ir, cfg, enters, leaves)
    phics_to_cells!(ir, cfg, phics, upsilons, named)
    return take_handlers!(ir, cfg, enters, leaves)
end

# The phics and upsilons of `cfg`, and the phic each upsilon feeds, checked: an upsilon
# feeds one phic, and its own value is used by nothing.
function phics_and_upsilons(ir::IR, cfg::Op)
    phics = Op[]
    upsilons = Op[]
    for r in regions(ir, cfg), op in ops(ir, r)
        k = ir.op_kind[op.id]
        k == K_JL_PHIC && push!(phics, op)
        k == K_JL_UPSILON && push!(upsilons, op)
    end
    named = Dict{Op, Op}()          # upsilon => its phic
    for p in phics, o in words(ir, p)
        u = token(o)
        haskey(named, u) &&
            throw(LiftError(ir, :exceptions, "an upsilon feeds two phics", u))
        named[u] = p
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
        # the phic's value is read from the cell, keeping its id
        # (a cell's accesses claim nothing: the phic's and upsilons' flags say what
        # Julia's optimizer may do with them, which is not what holds for a cell)
        g = emit!(Builder(ir, before(p); loc = ir.op_loc[p.id]), K_CELL_GET, Any[cells[p]],
                  Any[T])
        swap_bindings!(ir, completion(p), (1,), completion(g), (1,))
        info.unused[g] = info.unused[p]
        discard!(ir, p)
    end
    for u in upsilons
        v = only(results(ir, u))
        p = get(named, u, nothing)
        if p !== nothing
            s = emit!(Builder(ir, before(u); loc = ir.op_loc[u.id]), K_CELL_SET,
                      Any[cells[p], words(ir, u)...])
            info.stmt_type[s] = value_type_of(info, ir, v)
        end
        # an upsilon no phic names stores what nothing reads
        discard!(ir, u)
    end
end

value_type_of(info::JuliaInfo, ir::IR, v::Value) = something(info.lattice[v], ir.val_type[v.id])

# (see the top of this file) Each block that starts with `pop_exception`s of catches
# deeper than the block itself (with `nothing` statements between them), and whose
# predecessors all end in a `leave` and branch to it, gets those pops moved before the
# leave in each predecessor (a copy in all but the first).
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
                    # (a prefix of them: two pops do not commute)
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
                        info.unused[q] = info.unused[p]
                        foreach((a, b) -> (info.lattice[b] = info.lattice[a]), results(ir, p), results(ir, q))
                    end
                end
            end
            changed = true
        end
    end
end
