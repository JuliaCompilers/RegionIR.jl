# Profiles (PLAN §3.8): named sets of predicates on top of the structural verifier, so a
# consumer can ask for the form its target can express.
#
#   :cfg     flat explicit-edge CFG: the root is `[cfg; unreachable]`, the `cfg` has no
#            results, its blocks hold no operation that owns regions, and they end in
#            branches between them, `return` or `unreachable`
#   :exits   structured, with typed exits to any enclosing operation and `return`
#            anywhere; a `cfg` (an island of unstructured control flow) only with
#            `islands = :allow`
#   :single_exit
#            structured, every region left only through its owner (IRStructurizer's
#            contract, PLAN §3.8): `yield` to the owner; `continue` and `break` to the
#            nearest enclosing loop, from its body or through `if` arms (never out of a
#            try); `break` to the nearest enclosing try from its protected body,
#            through `if` arms and the handlers of trys inside it (never across a loop,
#            nor from its own handler); `return` in the function body, an `if` arm or
#            a try's handler outside any loop, never in a protected body; `unreachable`
#            there, in a try's body or handler through `if` arms (code that throws stays
#            protected, also in a loop around the try), and right after an operation
#            that never completes (a loop or try without an exit, an `if` whose arms
#            both leave). The operations that own
#            regions are `if`, `loop`, `block` (left by its `yield` only), `try`,
#            `scf.for` and `scf.while`, and a `cfg` island with `islands = :allow`,
#            inside which nothing is checked.

const PROFILES = (:cfg, :exits, :single_exit)

function check_profile_args(profile, islands, promote::Bool = false)
    profile === nothing || profile in PROFILES ||
        throw(ArgumentError("unknown profile :$profile; expected one of $(join(PROFILES, ", "))"))
    islands in (:forbid, :allow) ||
        throw(ArgumentError("`islands` must be :forbid or :allow, not :$islands"))
    promote && profile !== :single_exit &&
        throw(ArgumentError("loops are promoted in :single_exit output only, not :$profile"))
end

function verify_profile!(v::Verifier, profile::Symbol, islands::Symbol)
    ir = v.ir
    if profile === :cfg
        os = collect(ops(ir, ROOT))
        if !(length(os) == 2 && ir.op_kind[os[1].id] == K_CFG && ir.op_kind[os[2].id] == K_UNREACHABLE)
            issue!(v, NO_OP, "profile :cfg: the function body is not one `cfg` followed by `unreachable`")
            return
        end
        cfg = os[1]
        isempty(results(ir, cfg)) || issue!(v, cfg, "profile :cfg: the cfg has results")
        for r in regions(ir, cfg), op in ops(ir, r)
            k = ir.op_kind[op.id]
            if ownsregions(k)
                issue!(v, op, "profile :cfg: $k inside a block")
            elseif isterminator(k)
                ki = kindinfo(k)
                flat = k == K_RETURN || k == K_UNREACHABLE ||
                       ki.terminator == EXPLICIT && all(==(EDGE_BLOCK), ki.edges)
                flat || issue!(v, op, "profile :cfg: $k is not a branch between blocks")
            end
        end
    elseif profile === :exits
        islands === :allow && return
        walk(ir) do op
            ir.op_kind[op.id] == K_CFG &&
                issue!(v, op, "profile :exits: an unstructured cfg island, and `islands = :forbid`")
        end
    elseif profile === :single_exit
        check_single_exit!(v, ROOT, islands)
    end
end

const SINGLE_EXIT_OWNERS = (K_IF, K_LOOP, K_BLOCK, K_TRY, K_SCF_FOR, K_SCF_WHILE)

# In preorder, with a stack of its own so that how deeply the IR nests is not limited by
# Julia's: the next operation to check in each region being checked, innermost last.
function check_single_exit!(v::Verifier, r::Region, islands::Symbol)
    ir = v.ir
    stack = Int32[ir.reg_first[r.id]]
    while !isempty(stack)
        cur = pop!(stack)
        cur == 0 && continue
        push!(stack, ir.op_next[cur])
        check_single_exit!(v, Op(cur), islands, stack)
    end
end

# `op`; the regions to check inside it are pushed onto `stack`.
function check_single_exit!(v::Verifier, op::Op, islands::Symbol, stack::Vector{Int32})
    ir = v.ir
    k = ir.op_kind[op.id]
    if k == K_CFG
        islands === :allow ||
            issue!(v, op, "profile :single_exit: an unstructured cfg island, and `islands = :forbid`")
    elseif ownsregions(k)
        k in SINGLE_EXIT_OWNERS ||
            issue!(v, op, "profile :single_exit: $k owns regions")
        for sub in Iterators.reverse(regions(ir, op))
            push!(stack, ir.reg_first[sub.id])
        end
    elseif isterminator(k)
        msg = single_exit_problem(ir, op, k)
        msg === nothing || issue!(v, op, "profile :single_exit: " * msg)
    end
end

# The owners from the region of `op` outwards, up to (not including) `stop`.
function owners_between(ir::IR, op::Op, stop::Union{Op, Nothing})
    out = Op[]
    r = ir.op_parent[op.id]
    while true
        o = owner(ir, r)
        o == stop && return out
        o === nothing && return out
        push!(out, o)
        r = ir.op_parent[o.id]
    end
end

# Whether region `r` is the handler of `try` `o`.
is_handler(ir::IR, o::Op, r::Region) =
    ir.op_kind[o.id] == K_TRY && length(regions(ir, o)) == 2 && regions(ir, o)[2] == r

function single_exit_problem(ir::IR, t::Op, k::Kind)
    (k == K_YIELD || k == K_SCF_CONDITION) && return nothing
    if k == K_BREAK && ir.op_kind[completed_op(target(ir, only(edges(ir, t)))).id] == K_TRY
        # to the nearest protected body, through `if` arms and inner handlers
        T = completed_op(target(ir, only(edges(ir, t))))
        r = ir.op_parent[t.id]
        while true
            o = owner(ir, r)
            if o == T
                r == first(regions(ir, T)) && return nothing
                return "break to a try from its handler"
            end
            ir.op_kind[o.id] == K_IF || is_handler(ir, o, r) ||
                return "break to a try that is not the nearest, or across a loop"
            r = ir.op_parent[o.id]
        end
    elseif k == K_CONTINUE || k == K_BREAK
        tg = target(ir, only(edges(ir, t)))
        lp = k == K_CONTINUE ? owner(ir, entry_region(tg)) : completed_op(tg)
        ir.op_kind[lp.id] == K_LOOP ||
            return "$k to $(ir.op_kind[lp.id]), which is not a loop or try"
        all(o -> ir.op_kind[o.id] == K_IF, owners_between(ir, t, lp)) ||
            return "$k to a loop that is not the nearest, or from outside its body and `if` arms"
        return nothing
    elseif k == K_RETURN || k == K_UNREACHABLE
        # outwards through `if` arms and (for `return`) handlers, to the function body;
        # `unreachable` may also end up in a try
        r = ir.op_parent[t.id]
        while true
            o = owner(ir, r)
            o === nothing && return nothing
            if ir.op_kind[o.id] == K_TRY
                k == K_UNREACHABLE && return nothing
                is_handler(ir, o, r) || return "a value return inside a try's body"
            elseif ir.op_kind[o.id] != K_IF
                break
            end
            r = ir.op_parent[o.id]
        end
        if k == K_UNREACHABLE
            p = prev_op(ir, t)
            p !== nothing && never_completes(ir, p) && return nothing
        end
        return "$k inside a loop, or in a region other than the function body, `if` arms" *
               (k == K_RETURN ? " and handlers" : " and trys")
    end
    return "$k is not a structured exit"
end

# Whether nothing completes `op`: a loop or try that has no `break` to it and (a try) no
# region ending in `yield`, or an `if` neither arm of which ends in a `yield`.
function never_completes(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    k == K_LOOP && return isempty(breaks_to(ir, op))
    k == K_IF && return all(r -> ir.op_kind[terminator(ir, r).id] != K_YIELD, regions(ir, op))
    k == K_TRY && return isempty(breaks_to(ir, op)) &&
                         all(r -> ir.op_kind[terminator(ir, r).id] != K_YIELD, regions(ir, op))
    return false
end
