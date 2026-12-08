#=============================================================================
 Exception handling lifted from Julia IR: `enter`, `leave`, `pop_exception`, upsilons
 and phics become `try`s and cells (ported from IRStructurizer's test/exceptions.jl).

 The shapes below are functions with try/catch. Each is lifted by every backend of
 test/setup.jl (IRStructurizer 0.8 with `exceptions=:structured` as the oracle) and
 run on inputs that do and don't throw, directly and from inside a catch, comparing
 results, the exceptions a throw leaves on the stack, the `eh_log` side effects and
 the exception-stack depth (`eh_check`). Structural tests pin the lifted form: one
 `try` per handler, cells for what crosses into a handler, exits of protected bodies,
 where each `pop_exception` runs, the scope operand, and the shapes the lift refuses.
=============================================================================#

using RegionIR: IR, ROOT, LiftError, lift!, verify, walk, kind, regions, operands,
                results, arguments, terminator, token, isliteral, literal, edges, target,
                completed_op, iscompletion, owner, encloses,
                K_TRY, K_CELL, K_CELL_SET, K_CELL_GET, K_LOOP, K_BREAK, K_CONTINUE,
                K_YIELD, K_RETURN, K_UNREACHABLE, K_SCF_FOR, K_SCF_WHILE,
                K_JL_ENTER, K_JL_LEAVE, K_JL_UPSILON, K_JL_PHIC, K_JL_POP_EXCEPTION
using Core: SSAValue, ReturnNode, GotoNode, GotoIfNot, PhiNode, Argument
using Base: code_ircode
using Base.ScopedValues

const EH_LOG = Any[]
@noinline eh_log(@nospecialize(x)) = (push!(EH_LOG, x); nothing)
"""Throw `e`, logging it first. The test functions throw through this, so a log
also records the throws that a handler catches."""
@noinline eh_throw(@nospecialize(e)) = (push!(EH_LOG, (:throw, rt_payload(e))); throw(e))
@noinline eh_g(x::Int) = x > 10 ? eh_throw(ErrorException("big")) : x + 1
@noinline eh_h(x::Int) = x < 0 ? eh_throw(DomainError(x)) : x * 2
const EH_SV = ScopedValue(1)
@noinline eh_readsv() = EH_SV[]
# A counter a loop's condition reads: true for the first `n` calls since the reset.
const EH_NTICK = Ref(0)
@noinline eh_stack_depth() = length(current_exceptions())
@noinline eh_tick(n::Int) = (EH_NTICK[] += 1; EH_NTICK[] <= n)

"""
    eh_check(f, inputs; argtypes, optimize_until, backends) -> Vector{String}

Take `f`'s code (at the types of the first input tuple, or `argtypes`) through each
backend and run it on every input tuple, directly and from inside a catch; each
outcome must equal the direct call's (`rt_check`, test/setup.jl). Returns the
mismatches.
"""
function eh_check(f, inputs; argtypes = Tuple{map(typeof, first(inputs))...},
                  optimize_until = nothing, backends = BACKENDS)
    ir, _ = only(code_ircode(f, argtypes; optimize_until))
    return rt_check(EH_LOG, f, ir, inputs; backends, exceptions = :structured)
end

"""`eh_check` at `Tuple{Int}`, on single-integer inputs."""
eh_roundtrip(f, inputs; kwargs...) = eh_check(f, [(x,) for x in inputs]; kwargs...)

"""`eh_check` for hand-built `ir`, which runs as an `OpaqueClosure` for the expected
outcomes, and must return `results[i]` on `inputs[i]`. Returns the backends and inputs
whose outcomes differ or are not those results."""
function eh_ir_check(ir, inputs, results; backends = BACKENDS)
    orig = CC.copy(ir)
    @static if VERSION >= v"1.12-"
        orig.debuginfo.def = Symbol("hand_built")
    end
    f = Core.OpaqueClosure(orig)
    problems = Any[]
    for backend in backends
        g = rt_lower(roundtrip(backend, ir; exceptions = :structured))
        for args in inputs, run in (rt_outcome, rt_outcome_in_catch)
            isequal(run(EH_LOG, f, args...), run(EH_LOG, g, args...)) ||
                push!(problems, (nameof(backend), args, run))
        end
    end
    for (args, want) in zip(inputs, results)
        rt_outcome(EH_LOG, f, args...).result == (:ok, want) || push!(problems, (args, want))
    end
    return problems
end

"""`f`'s code at `argtypes` (or `ir`), imported and lifted to `profile`, verified."""
function eh_lifted(ir::CC.IRCode; profile = :single_exit, promote = false)
    r = IR(ir)
    lift!(r; profile, promote)
    verify(r; profile)
    return r
end
eh_lifted(f, argtypes = Tuple{Int}; kwargs...) =
    eh_lifted(first(only(code_ircode(f, argtypes))); kwargs...)

eh_all(ir) = (out = RegionIR.Op[]; walk(op -> push!(out, op), ir); out)
eh_ops(ir, k) = filter(op -> kind(ir, op) == k, eh_all(ir))
eh_trys(ir) = eh_ops(ir, K_TRY)
# The operations of kind `k` in region `r`, nested ones included.
eh_ops(ir, r::RegionIR.Region, k) = (out = RegionIR.Op[]; walk(op -> kind(ir, op) == k && push!(out, op), ir, r); out)
body(ir, t) = regions(ir, t)[1]
eh_text(ir) = sprint(show, MIME"text/plain"(), ir)
handler(ir, t) = regions(ir, t)[2]
# The `try` a `pop_exception` names.
popped(ir, p) = (only(operands(ir, p))).op

#----------------------------------------------------------------------------- shapes

eh_basic(x) = try eh_g(x) catch; -1 end
eh_exc(x) = try eh_g(x) catch e; e end
function eh_finally(x)
    r = 0
    try
        r = eh_g(x)
    finally
        r += 100
    end
    r
end
function eh_nested(x)
    try
        a = eh_g(x)
        try
            eh_h(a - 8)
        catch
            a - 5
        end
    catch
        -1
    end
end
function eh_upsilon(x)
    y = 0
    try
        y = x + 1
        y = eh_g(y)
        y = eh_h(y - 20)
    catch
        return y
    end
    y
end
eh_rethrow(x) = try eh_g(x) catch; x > 15 && rethrow(); -x end
function eh_return_in_try(x)
    try
        y = eh_g(x)
        if y > 5
            return y
        end
        eh_h(y - 3)
    catch
        0
    end
end
function eh_mixed_exit(x)   # an exit nested in an arm whose sibling stays in the try
    try
        if x > 0
            if x > 5
                return x * 3
            end
            y = eh_g(x)
        else
            y = eh_h(x)
        end
        y + 1
    catch
        -7
    end
end
function eh_dead_merge(x)   # an exit next to a throwing merge inside the try
    try
        if x > 3
            z = 1
        elseif x > 1
            return eh_g(x)
        else
            z = 2
        end
        eh_throw(ErrorException("boom $z"))
    catch
        -9
    end
end
# `eh_dead_merge` inside an `if`, with the exit leaving to the `if`'s merge: the
# block after the leave is that merge, so the try's continuation is the enclosing
# merge, and only the nested leave reaches it (Julia keeps a goto block after a
# leave, so this is built by hand). `x > 0` enters the try; in it, `x > 5` and
# `x <= 2` reach the throw, and `2 < x <= 5` leaves with `v`.
function eh_dead_merge_leave_ir()
    slt(a, b) = (Expr(:call, Core.Intrinsics.slt_int, a, b), Bool)
    x = Core.Argument(2)
    blocks = [
        (stmts=[slt(0, x), (GotoIfNot(SSAValue(1), 7), Any)], succs=[2, 7]),
        (stmts=[(Core.EnterNode(12), Any)], succs=[12, 3]),
        (stmts=[slt(5, x), (GotoIfNot(SSAValue(4), 8), Any)], succs=[4, 8]),
        (stmts=[(Expr(:call, eh_g, x), Int), (GotoNode(11), Any)], succs=[11]),
        (stmts=[(Expr(:leave, SSAValue(3)), Any)], succs=[6]),
        (stmts=[(PhiNode(Int32[5, 7], Any[SSAValue(14), 0]), Int),
                (ReturnNode(SSAValue(9)), Any)], succs=Int[]),
        (stmts=[(GotoNode(6), Any)], succs=[6]),
        (stmts=[slt(2, x), (GotoIfNot(SSAValue(12), 10), Any)], succs=[9, 10]),
        (stmts=[(Expr(:call, eh_g, x), Int), (GotoNode(5), Any)], succs=[5]),
        (stmts=[(Expr(:call, eh_g, x), Int), (GotoNode(11), Any)], succs=[11]),
        (stmts=[(PhiNode(Int32[4, 10], Any[SSAValue(6), SSAValue(16)]), Int),
                (Expr(:call, eh_log, SSAValue(18)), Nothing),
                (Expr(:call, eh_throw, ErrorException("z")), Union{}),
                (ReturnNode(), Union{})], succs=Int[]),
        (stmts=[(Expr(:pop_exception, SSAValue(3)), Nothing), (ReturnNode(-1), Any)],
         succs=Int[]),
    ]
    return build_ir(blocks, Any[Tuple{}, Int])
end
function eh_nested_return(x)   # `return` pops two handlers; pop_exception after leave
    try
        try
            return eh_g(x)
        catch
            return eh_h(x)
        end
    catch
        return 0
    end
end
function eh_try_in_loop(n)
    s = 0
    for i in 1:n
        try
            s += eh_g(i)
        catch
            s -= 1
        end
    end
    s
end
function eh_loop_in_try(n)
    try
        s = 0
        for i in 1:n
            s += eh_g(i)
        end
        s
    catch
        -1
    end
end
function eh_break_in_try(n)
    s = 0
    i = 0
    while true
        i += 1
        try
            s += eh_g(i)
            s > n && break
        catch
            s = -s
            break
        end
    end
    s
end
function eh_continue_from_catch(n)
    s = 0
    i = 0
    while i < n
        i += 1
        try
            s += eh_g(i * 3)
        catch
            continue
        end
        s += 1
    end
    s
end
function eh_throw_in_loop_in_try(n)
    try
        s = 0
        for i in 1:n
            i == 7 && eh_throw(ArgumentError("seven"))
            s += i
        end
        s
    catch e
        e isa ArgumentError ? -7 : -1
    end
end
function eh_throw_in_try_in_loop(n)
    s = 0
    i = 0
    while i < n
        i += 1
        try
            i == 3 && eh_throw(ArgumentError("three"))
            s += i
        catch
            s -= 100
        end
    end
    s
end
function eh_return_from_inner_catch(n)   # inner catch returns out of a loop and an outer try
    try
        s = eh_h(n)
        for i in 1:n
            try
                s += eh_g(i)
            catch
                return -s
            end
        end
        s + eh_h(n - 20)
    catch
        -1
    end
end
function eh_finally_break(n)
    s = 0
    for i in 1:n
        try
            s += eh_g(i)
            s > 10 && break
        finally
            eh_log(i)
        end
    end
    s
end
function eh_finally_return(x)
    try
        return eh_g(x)
    catch
        return -1
    finally
        x > 100 && eh_log(x)
    end
end
function eh_try_in_catch(n)
    s = 0
    for i in 1:n
        try
            s += eh_g(i)
        catch
            try
                s += eh_h(-i)
            catch
                s -= 1
            end
        end
    end
    s
end
function eh_three_levels(x)
    try
        a = eh_g(x)
        try
            b = eh_h(a - 8)
            try
                eh_g(b)
            catch
                b + 1000
            end
        catch
            a + 100
        end
    catch
        -1
    end
end
function eh_sequential(x)
    a = try eh_g(x) catch; 1 end
    b = try eh_h(x - 5) catch; 2 end
    a + b
end
function eh_goto_out(x)
    try
        y = eh_g(x)
        y > 5 && @goto out
        return y
    catch
        return -1
    end
    @label out
    return 1000
end
function eh_lazy(n)   # a variable first defined in a catch: undefined on loop entry
    local acc
    i = 0
    while i < n
        i += 1
        try
            eh_g(i)
        catch
            if !@isdefined(acc)
                acc = Int[]
            end
            push!(acc, i)
        end
    end
    @isdefined(acc) ? length(acc) : 0
end
eh_scoped(x) = @with EH_SV => x begin; eh_readsv() + eh_g(x) end
eh_scope_only(x) = @with EH_SV => x begin; x + 1 end   # nothrow body: EnterNode(0, scope)
# Inlined ScopedValue reads: the phi of the read is narrower than the value
# feeding it (an `Any` yield into an `Int` slot unless narrowed).
eh_scoped_inline(x) = @with EH_SV => x begin; EH_SV[] + eh_g(x) end
eh_scoped_inline_try(x) = try @with EH_SV => x begin; eh_g(EH_SV[]) end catch; EH_SV[] end
# A body that cannot complete normally: the catch dominates everything after it.
# A try that reads `EH_SV`, entered with a literal `nothing` scope (an empty scope:
# the read sees the default) or with no scope (the read sees the caller's).
function eh_nothing_scope_ir(scoped::Bool)
    enter = scoped ? Core.EnterNode(4, nothing) : Core.EnterNode(4)
    blocks = [
        (stmts=[(enter, Any)], succs=[4, 2]),
        (stmts=[(Expr(:call, eh_readsv), Int), (Expr(:leave, SSAValue(1)), Any)], succs=[3]),
        (stmts=[(ReturnNode(SSAValue(2)), Any)], succs=Int[]),
        (stmts=[(Expr(:pop_exception, SSAValue(1)), Nothing), (ReturnNode(-1), Any)],
         succs=Int[]),
    ]
    return build_ir(blocks, Any[Tuple{}])
end
function eh_throwing_body_in_loop(n)
    for i in 1:n
        try
            eh_throw(ErrorException("x"))
        catch
        end
    end
    n
end
function eh_throwing_body_two_exits(x)
    x < -5 && @goto big
    if x > 0
        try
            eh_g(x + 20)
        catch
        end
        x > 5 && @goto big
    end
    return 0
    @label big
    return 1
end
# `Base.wait_forever`'s shape: an endless loop around a try whose body is an endless
# loop. Not run, since it never returns.
function eh_endless(x)
    while true
        try
            while true
                eh_log(eh_g(x))
            end
        catch e
            eh_log(e)
        end
    end
end
# Nested exceptions of one type: only the message tells them apart.
function eh_same_type(x)
    try
        try
            eh_throw(ErrorException("inner $x"))
        catch
            x > 5 && eh_throw(ErrorException("outer $x"))
            rethrow()
        end
    catch e
        x > 10 && rethrow()
        (e::ErrorException).msg
    end
end
# An exit out of a try nested in a catch: Julia pops the catch's exception before
# it leaves the nested try, so the leave block is still inside the handler.
function eh_break_from_try_in_catch(x)
    for i in 1:3
        try
            x > i && eh_throw(ErrorException("a $i"))
        catch
            try
                eh_log(i)
                x > 5 && break
            catch
            end
        end
    end
    x
end
function eh_return_from_try_in_catch(x)
    try
        try
            x > 0 && eh_throw(ErrorException("a"))
        catch
            try
                eh_log(9)
                return x
            catch
            end
        end
    finally
        eh_log(1)
    end
    -x
end
# The first try's body always returns, so its catch dominates the second try,
# which must not join the first try's handler.
# A catch that returns out of an enclosing try and a loop: Julia leaves the outer
# try, then pops the inner catch's exception.
function eh_return_from_nested_catch_in_loop(x)
    w = 0
    while w < 3
        w += 1
        try
            try
                x > w && eh_throw(ErrorException("a $w"))
            catch
                x > 5 && return x
            end
            x > 9 && eh_throw(ErrorException("b"))
        catch
        end
    end
    x
end
# A `continue` out of a try nested in a catch: Julia pops the catch's exception,
# then leaves the nested try. The body always throws, so the catch dominates the
# loop's latch.
function eh_continue_from_try_in_catch(x)
    for i in 1:3
        try
            eh_throw(ErrorException("a $i"))
        catch
            try
                x > 4 && eh_throw(ErrorException("b $i"))
                continue
            catch
                eh_log(i)
            end
        end
        eh_log(-i)
    end
    x
end
function eh_continue_from_try_in_catch_in_try(x)
    try
        for i in 1:3
            try
                eh_throw(ErrorException("a $i"))
            catch
                try
                    x > 4 && eh_throw(ErrorException("b $i"))
                    continue
                catch
                    eh_log(i)
                end
            end
            eh_log(-i)
        end
    catch
    end
    x
end
# A `finally` that returns after a throw. Julia 1.11 leaves the exception on the
# exception stack here, in the direct call and the round trip alike.
function eh_return_from_finally(x)
    try
        eh_g(x)
    finally
        x > 5 && return -x
    end
end
# A try nested in a catch, in a loop, whose exits pop the catch's exception at
# different points: the `break` pops it in the nested catch, the `return` after
# leaving the nested try. The nested try's continuation is still in the catch.
function eh_return_or_break_from_try_in_catch(x)
    for i in 1:3
        try
            eh_log(i)
            x > 7 && eh_throw(ErrorException("a $i"))
        catch
            try
                x > -2 && eh_throw(ErrorException("b $i"))
                return x
            catch
                break
            end
        end
    end
    -x
end
# `continue` and `break` from a catch in an inner loop: the inner loop's two exits
# meet in a block with arguments right before the outer back edge.
function eh_exits_from_catch_in_nested_loops(x)
    w = 0
    while w < 3
        w += 1
        v = 0
        while v < 3
            v += 1
            try
                x > 1 && eh_throw(ErrorException("a $v"))
                x += 11
            catch
                x > 7 && break
                x > 5 && continue
                x += 1
            end
        end
    end
    x
end
# A catch returns out of a try nested in another catch, itself in a try body: the
# return leaves two trys and pops two catches' exceptions at once.
function eh_return_across_catches_and_trys(x)
    try
        try
            eh_log(10)
            x > 5 && eh_throw(ErrorException("a"))
        catch
            try
                try
                    eh_throw(ErrorException("b"))
                catch
                    eh_log(0)
                    return x
                end
            catch
                rethrow()
            end
        end
    catch
    end
    -x
end
# A catch that either runs a try of its own or not, both paths joining at a block
# that pops the outer catch. The inner path reaches the join holding two
# exceptions, the other path one. `inner_first` puts the inner path on the
# branch's first edge, so the state analysis reaches the join through it first.
function eh_split_join_ir(inner_first::Bool)
    thr = (Expr(:call, Core.throw, ErrorException("a")), Union{})
    unreachable = (ReturnNode(), Union{})
    # %1 = enter (outer); %6 = enter (inner); the join pops %1.
    D, I, J = inner_first ? (8, 4, 7) : (4, 5, 8)
    blocks = Vector{Any}(undef, 9)
    blocks[1] = (stmts=[(Core.EnterNode(3), Any)], succs=[3, 2])
    blocks[2] = (stmts=[thr, unreachable], succs=Int[])
    blocks[3] = (stmts=[(GotoIfNot(Core.Argument(2), inner_first ? D : I), Any)],
                 succs=inner_first ? [I, D] : [D, I])
    blocks[D] = (stmts=[(GotoNode(J), Any)], succs=[J])
    blocks[I] = (stmts=[(Core.EnterNode(I + 2), Any)], succs=[I + 2, I + 1])
    blocks[I+1] = (stmts=[thr, unreachable], succs=Int[])
    blocks[I+2] = (stmts=[(GotoNode(J), Any)], succs=[J])
    blocks[J] = (stmts=[(Expr(:pop_exception, SSAValue(1)), Nothing), (GotoNode(9), Any)],
                 succs=[9])
    blocks[9] = (stmts=[(ReturnNode(Core.Argument(2)), Any)], succs=Int[])
    return build_ir(blocks, Any[Tuple{}, Bool])
end

# A try B in catch A whose two arms each pop A's exception and then share one
# `leave B`, with a handler that rethrows. The leave is shared, so the pops stay
# inside B, one handler deeper than catch A, where `%A` is still in scope.
function eh_shared_leave_ir()
    blocks = [
        (stmts=[(Core.EnterNode(3), Any)], succs=[3, 2]),
        (stmts=[(Expr(:call, Core.throw, ErrorException("a")), Union{}), (ReturnNode(), Union{})],
         succs=Int[]),
        (stmts=[(Core.EnterNode(9), Any)], succs=[9, 4]),
        (stmts=[(GotoIfNot(Core.Argument(2), 6), Any)], succs=[5, 6]),
        (stmts=[(Expr(:call, eh_log, 1), Nothing), (Expr(:pop_exception, SSAValue(1)), Nothing),
                (GotoNode(7), Any)], succs=[7]),
        (stmts=[(Expr(:call, eh_log, 2), Nothing), (Expr(:pop_exception, SSAValue(1)), Nothing)],
         succs=[7]),
        (stmts=[(Expr(:leave, SSAValue(4)), Any)], succs=[8]),
        (stmts=[(ReturnNode(Core.Argument(2)), Any)], succs=Int[]),
        (stmts=[(Expr(:call, rethrow), Union{}), (ReturnNode(), Union{})], succs=Int[]),
    ]
    return build_ir(blocks, Any[Tuple{}, Bool])
end
function eh_try_after_returning_try(x)
    try
        eh_log(10)
        return x
    catch
    end
    try
        x += 1
        eh_log(5)
    catch
    end
    x
end

# A loop in a catch that has a finally: its `return` pops the catch's exception at
# once, its `break` pops it after the loop. The branch between the two joins a path
# that holds the exception and one that does not.
function eh_break_or_return_from_loop_in_catch(x)
    y = 0
    try
        x > 0 && eh_throw(ErrorException("a"))
    catch
        for i in 1:3
            x < 2i && continue
            x > 5 && break
            return x + i
        end
    finally
        y = x + 10
    end
    x * 10 + y
end
# A `continue` in a finally overrides the `break` in the catch it wraps, all in an
# outer catch. On the finally's catch path the outer exception is popped at once;
# on its normal path the rest of the finally runs first.
function eh_continue_in_finally_in_catch(x)
    for i in 1:3
        try
            x > i && eh_throw(ErrorException("a"))
        catch
            try
                try
                    x > 5 && eh_throw(ErrorException("b"))
                catch
                    break
                finally
                    eh_log(8)
                end
            finally
                x > 7 && return x + i
                continue
            end
        end
        eh_log(i)
    end
    x
end

# A `break` from a try in a catch nested in another catch pops both exceptions,
# then leaves the try. Split into one pop per catch, both pops move past the leave.
function eh_break_from_try_in_nested_catches(x)
    for i in 1:3
        try
            x > 0 && eh_throw(ErrorException("a"))
        catch
            try
                x > 1 && eh_throw(ErrorException("b"))
            catch
                try
                    x > 2 && break
                    eh_log(1)
                catch
                end
            end
        end
        eh_log(i)
    end
    x
end

# The same with a try around the middle catch: a `break` from the innermost catch
# pops three catches' exceptions and leaves two trys (`pop A; leave Y; leave X`).
# The middle pop has to pass one leave, the outer pop both.
function eh_break_from_catch_in_trys_in_catches(x)
    for i in 1:3
        try
            x > 0 && eh_throw(ErrorException("a"))
        catch
            try
                try
                    x > 1 && eh_throw(ErrorException("b"))
                catch
                    try
                        try
                            x > 2 && eh_throw(ErrorException("c"))
                        catch
                            x > 3 && break
                            eh_log(3)
                        end
                        eh_log(4)
                    catch
                    end
                end
                eh_log(5)
            catch
            end
        end
        eh_log(i)
    end
    x
end

# A finally that may return, in a try in a catch. The mux for the middle try's exits
# joins a path holding the outer catch's exception with one that also holds the
# finally's.
function eh_maybe_return_from_finally_in_catch(x)
    try
        eh_g(x)
    catch
        try
            try
                eh_h(x - 15)
            finally
                isodd(x) && return 42
            end
        catch
            eh_log(x)
        end
    end
    0
end

# A `continue` from a catch in a loop on one path, a throw on the other two: the
# throw joins two arms of the handler's branches, one of which leaves the handler.
function eh_continue_or_throw_from_catch(x)
    for i in 1:3
        try
            eh_throw(ErrorException("a"))
        catch
            x > -10 && i == 1 && continue
            throw(DomainError(i))
        end
    end
    return 0
end
# A `@goto` out of a catch around a try/catch, past code the catch reaches otherwise.
function eh_goto_from_catch_past_try(x)
    try
        eh_throw(ErrorException("a"))
    catch
        try
            try eh_log(1) catch; eh_log(2) end
        catch
            x > 1 && @goto done
        end
        eh_log(3)
        return 2
    end
    @label done
    return 0
end
# Values defined in a protected body and read after the try: under `:exits` they leave
# through the try's results (and, from an inner try, through the outer one's label).
function eh_carry(x)
    local y
    try
        y = eh_g(x)
    catch
        return -1
    end
    return y + 1
end
function eh_carry_nested(x)
    local y
    try
        try
            y = eh_g(x)
        catch
            return -1
        end
        eh_h(y - 5)
    catch
        return -2
    end
    return y * 3
end

# A store in a loop's condition, read by the catch after the loop ends: promotion must
# keep the cell's sets.
function eh_store_in_while(x)
    z = 99
    try
        i = 0
        while (z = i; i < 3)
            i += 1
        end
        eh_h(x)
    catch
        return z
    end
    return -1
end
# A GC preservation region begun in a try's body and ended after it: its token cannot
# reach the end through the try's result, so it is begun again there.
function eh_preserve_across(v::Vector{Int}, n::Int)
    local token
    try
        token = Base.@_gc_preserve_begin v
        eh_g(n)
    catch
        return -1
    end
    Base.@_gc_preserve_end token
    return n
end
@noinline eh_make_root(v) = copy(v)
eh_root_var = [1, 2]
function eh_preserve_global(n::Int)
    local token
    try
        token = Base.@_gc_preserve_begin eh_root_var
        eh_g(n)
    catch
        return -1
    end
    Base.@_gc_preserve_end token
    return n
end
# the same, preserving an object made inside the try, which the token begun again reads
function eh_preserve_made(v::Vector{Int}, n::Int)
    local token
    try
        x = eh_make_root(v)
        token = Base.@_gc_preserve_begin x
        eh_g(n)
    catch
        return -1
    end
    Base.@_gc_preserve_end token
    return n
end
# Trys in a loop in the handler of a try six levels down the dominator tree. The block
# that ends the body of the try before the loop with a `leave` gets its terminator split
# off into a new block, numbered after the others, which dominates the loop: the trys in
# the loop are deeper in the dominator tree than the outer one, but not if their depth
# is read in block-number order.
function eh_trys_in_loop_after_split_leave(n::Int, c::Bool, d::Bool, e::Bool)
    c && eh_log(:a)
    d && eh_log(:b)
    e && eh_log(:c)
    c && eh_log(:d)
    d && eh_log(:e)
    e && eh_log(:f)
    try
        eh_g(n)
    catch
        try
            eh_h(n - 15)
        catch
            return -1
        end
        i = 0
        while i < n
            i += 1
            try
                eh_g(i + 5)
            catch
                try
                    eh_g(i + 2)
                catch
                    i > 5 && return 2
                end
                return 1
            end
        end
    end
    return 0
end
const EH_CASES = [
    (eh_basic, (1, 20)), (eh_exc, (1, 20)), (eh_finally, (1, 20)), (eh_nested, (1, 5, 20)),
    (eh_upsilon, (1, 15, 20)), (eh_rethrow, (1, 12, 20)), (eh_return_in_try, (1, 7, 20)),
    (eh_mixed_exit, (-3, 0, 2, 7, 20)), (eh_dead_merge, (0, 2, 5, 20)),
    (eh_nested_return, (1, 20, -20)), (eh_try_in_loop, (0, 3, 15)),
    (eh_loop_in_try, (0, 5, 15)), (eh_break_in_try, (3, 20, 100)),
    (eh_continue_from_catch, (0, 2, 6)), (eh_throw_in_loop_in_try, (0, 5, 9)),
    (eh_throw_in_try_in_loop, (0, 2, 5)), (eh_return_from_inner_catch, (0, 3, 15, 25)),
    (eh_finally_break, (0, 3, 15)), (eh_finally_return, (1, 20)),
    (eh_try_in_catch, (0, 5, 15)), (eh_three_levels, (1, 5, 9, 15)),
    (eh_sequential, (1, 3, 20)), (eh_goto_out, (1, 7, 20)), (eh_lazy, (0, 5, 15)),
    (eh_scoped, (3, 20)), (eh_scope_only, (3, 20)),
    (eh_scoped_inline, (3, 20)), (eh_scoped_inline_try, (3, 20)),
    (eh_throwing_body_in_loop, (0, 3)), (eh_throwing_body_two_exits, (-9, -1, 3, 9)),
    (eh_same_type, (1, 7, 12)),
    (eh_break_from_try_in_catch, (-2, 0, 1, 3, 7)),
    (eh_return_from_try_in_catch, (-2, 0, 3)),
    (eh_try_after_returning_try, (0, 3)),
    (eh_return_from_nested_catch_in_loop, (-2, 0, 3, 7, 12)),
    (eh_continue_from_try_in_catch, (-2, 3, 7)),
    (eh_continue_from_try_in_catch_in_try, (-2, 3, 7)),
    (eh_return_from_finally, (1, 7, 12, 20)),
    (eh_return_or_break_from_try_in_catch, (-5, 0, 9)),
    (eh_exits_from_catch_in_nested_loops, (-5, 0, 3, 6, 8)),
    (eh_return_across_catches_and_trys, (1, 7)),
    (eh_break_or_return_from_loop_in_catch, (-1, 1, 3, 7)),
    (eh_continue_in_finally_in_catch, (0, 2, 6, 9)),
    (eh_break_from_try_in_nested_catches, (0, 1, 2, 5)),
    (eh_break_from_catch_in_trys_in_catches, (0, 1, 2, 3, 5)),
    (eh_maybe_return_from_finally_in_catch, (1, 11, 12, 15, 16)),
    (eh_continue_or_throw_from_catch, (-20, -3, 2)),
    (eh_goto_from_catch_past_try, (0, 2)),
    (eh_carry, (1, 20)), (eh_carry_nested, (1, 3, 20)),
]

@testset "exceptions" begin

@testset "round trip: $(nameof(f))" for (f, inputs) in EH_CASES
    @test any(s -> s isa Core.EnterNode, first(only(code_ircode(f, (Int,)))).stmts.stmt)
    @test isempty(eh_roundtrip(f, inputs))
end

@testset "round trip: a GC preservation token across a try" begin
    @test isempty(eh_check(eh_preserve_across, [([1, 2], 3), ([1, 2], 20)]))
    @test isempty(eh_check(eh_preserve_made, [([1, 2], 3), ([1, 2], 20)]))
    # a global that is not constant (a typed one), preserved directly: read into a value
    # inside the try first (which only the lift does: not every Julia version takes
    # such a global in that position)
    code = first(only(code_ircode(eh_preserve_global, (Int,))))
    k = findfirst(st -> Meta.isexpr(st, :gc_preserve_begin), code.stmts.stmt)
    code.stmts.stmt[k] = Expr(:gc_preserve_begin, GlobalRef(Base, :stdout))
    @test isempty(rt_check(EH_LOG, eh_preserve_global, code, [(3,), (20,)]; backends = [SINGLE]))
end

@testset "round trip: trys in a loop after a split leave" begin
    # structured by the single-exit lift, not kept as an island
    r = eh_lifted(eh_trys_in_loop_after_split_leave, Tuple{Int, Bool, Bool, Bool})
    @test length(eh_trys(r)) == 4
    @test isempty(eh_check(eh_trys_in_loop_after_split_leave,
                           [(3, false, true, false), (12, true, false, true), (20, false, false, false)]))
end

@testset "round trip: a store in a loop's condition, read by the catch" begin
    # (IRStructurizer 0.8 rejects its own lift of it: not the oracle here)
    @test isempty(eh_roundtrip(eh_store_in_while, (-1, 1);
                               backends = filter(!=(LEGACY), BACKENDS)))
    r = IR(first(only(code_ircode(eh_store_in_while, (Int,)))))
    lift!(r; profile = :single_exit, promote = true)
    RegionIR.expand_loops!(r)
    @test rt_lower(CC.IRCode(r))(-1) == 3 == eh_store_in_while(-1)
end

@testset "round trip: hand-built IR" begin
    @test isempty(eh_ir_check(eh_dead_merge_leave_ir(), [(-1,), (1,), (3,), (7,)], []))
    for c in (false, true)
        @test isempty(eh_ir_check(eh_shared_leave_ir(), [(c,)], [c]))
        @test isempty(eh_ir_check(eh_split_join_ir(c), [(false,), (true,)], [false, true]))
    end
end

@testset "one try per handler, nothing of Julia's form left" begin
    for (f, _) in EH_CASES, profile in (:single_exit, :exits)
        code = first(only(code_ircode(f, (Int,))))
        r = eh_lifted(code; profile)
        @test length(eh_trys(r)) == count(s -> s isa Core.EnterNode, code.stmts.stmt)
        @test all(op -> !(kind(r, op) in (K_JL_ENTER, K_JL_LEAVE, K_JL_UPSILON, K_JL_PHIC)),
                  eh_all(r))
        # every `pop_exception` names a try with a handler
        @test all(p -> kind(r, popped(r, p)) == K_TRY, eh_ops(r, K_JL_POP_EXCEPTION))
    end
end

@testset "the lift keeps the import's record" begin
    # the lift works on a copy of the IR that replaces it: what came from a statement
    # still says which
    code = first(only(code_ircode(eh_basic, (Int,))))
    r = IR(code)
    calls = filter(op -> kind(r, op) == RegionIR.K_JL_INVOKE, eh_all(r))
    before = Dict(op => RegionIR.imported_statement(r, op) for op in calls)
    @test all(!isnothing, values(before))
    lift!(r; profile = :single_exit)
    @test !isempty(eh_trys(r))
    @test all(op -> RegionIR.imported_statement(r, op) == before[op], calls)
    @test all(i -> code.stmts.stmt[i] isa Expr && code.stmts.stmt[i].head === :invoke,
              values(before))
end

@testset "a try's shape: body, handler, results" begin
    r = eh_lifted(eh_basic)
    t = only(eh_trys(r))
    @test length(regions(r, t)) == 2
    @test isempty(operands(r, t))                   # no scope
    @test only(RegionIR.type(r, v) for v in results(r, t)) == Int
    # the handler pops its exception and the try completes with -1
    @test only(eh_ops(r, handler(r, t), K_JL_POP_EXCEPTION)) |> p -> popped(r, p) == t
    # back to Julia IR: one enter, its pop, and a leave on the body's exit
    code = CC.IRCode(r)
    @test count(s -> s isa Core.EnterNode, code.stmts.stmt) == 1
    @test count(s -> Meta.isexpr(s, :leave), code.stmts.stmt) == 1
end

@testset "phics become cells" begin
    r = eh_lifted(eh_upsilon)
    t = only(eh_trys(r))
    c = only(eh_ops(r, K_CELL))
    # declared at the start of the function body, read once in the handler
    @test RegionIR.parent(r, c) == ROOT
    @test RegionIR.type(r, only(results(r, c))) == RegionIR.Cell{Int}
    get_ = only(eh_ops(r, K_CELL_GET))
    @test encloses(r, handler(r, t), RegionIR.parent(r, get_))
    # set once before the try (the value on entry) and after each definition in it
    sets = eh_ops(r, K_CELL_SET)
    @test length(sets) >= 3
    @test count(s -> encloses(r, body(r, t), RegionIR.parent(r, s)), sets) == length(sets) - 1
    # the handler returns what it read
    @test only(eh_ops(r, handler(r, t), K_RETURN)) |> ret ->
        (only(operands(r, ret))) == only(results(r, get_))
end

@testset "exits of a protected body break to its try" begin
    # an exit nested in an arm whose sibling stays in the try
    r = eh_lifted(eh_mixed_exit)
    t = only(eh_trys(r))
    brks = filter(op -> target(r, only(edges(r, op))) == RegionIR.completion(t), eh_ops(r, K_BREAK))
    @test !isempty(brks)
    @test all(b -> encloses(r, body(r, t), RegionIR.parent(r, b)), brks)
    # no `continue` or `break` to a loop leaves a try, and no value return its body
    for (f, _) in EH_CASES
        r = eh_lifted(f)
        for t in eh_trys(r)
            for op in eh_ops(r, body(r, t), K_RETURN)
                @test false
            end
            for rg in regions(r, t), op in [eh_ops(r, rg, K_BREAK); eh_ops(r, rg, K_CONTINUE)]
                tg = target(r, only(edges(r, op)))
                o = iscompletion(tg) ? completed_op(tg) : owner(r, RegionIR.entry_region(tg))
                @test kind(r, o) != K_LOOP || encloses(r, rg, RegionIR.parent(r, o))
            end
        end
    end
end

@testset "a return out of two trys" begin
    ir = first(only(code_ircode(eh_nested_return, (Int,))))
    @test any(s -> Meta.isexpr(s, :leave) && length(s.args) == 2, ir.stmts.stmt)
    r = eh_lifted(ir)
    outer = only(t for t in eh_trys(r) if !isempty(eh_ops(r, body(r, t), K_TRY)))
    inner = only(eh_ops(r, body(r, outer), K_TRY))
    # Julia leaves the outer try, then pops the inner catch's exception: the pop moves
    # before the leave, into the inner catch
    @test any(p -> popped(r, p) == inner, eh_ops(r, handler(r, inner), K_JL_POP_EXCEPTION))
    @test all(p -> popped(r, p) != inner, eh_ops(r, handler(r, outer), K_JL_POP_EXCEPTION))
    # in single-exit form the return leaves the inner try, then the outer one
    @test isempty(eh_ops(r, body(r, outer), K_RETURN))
end

@testset "pop_exception runs in its try's handler" begin
    r = eh_lifted(eh_try_in_loop)
    t = only(eh_trys(r))
    lp = only(o for o in eh_all(r) if kind(r, o) in (K_LOOP, K_SCF_FOR, K_SCF_WHILE))
    @test encloses(r, only(regions(r, lp)), RegionIR.parent(r, t))
    pops = [o for o in eh_all(r) if kind(r, o) == K_JL_POP_EXCEPTION]
    @test !isempty(pops) && all(p -> encloses(r, regions(r, t)[2], RegionIR.parent(r, p)), pops)
    # after the loop, the try has run (every iteration enters it first), and Julia
    # would find the depth the pop restores, but a pop runs in the handler
    b = RegionIR.Builder(r, RegionIR.after(lp))
    RegionIR.add!(b, K_JL_POP_EXCEPTION, RegionIR.Token(t); types = (Nothing,))
    @test any(i -> occursin("not in the handler", i.message), verify(r; throw = false))
end

@testset "loops: the try stays inside the loop, exits leave from its continuation" begin
    r = eh_lifted(eh_try_in_loop)
    lp = only(eh_ops(r, K_LOOP))
    @test length(eh_ops(r, only(regions(r, lp)), K_TRY)) == 1
    # a throw inside the try inside the loop stays in the try
    r = eh_lifted(eh_throw_in_try_in_loop)
    t = only(eh_trys(r))
    @test !isempty(eh_ops(r, body(r, t), K_UNREACHABLE))
    # `break` out of a try: the loop's exit follows the try
    r = eh_lifted(eh_break_in_try)
    t = only(eh_trys(r))
    lp = only(eh_ops(r, K_LOOP))
    @test all(op -> target(r, only(edges(r, op))) != RegionIR.completion(lp),
              eh_ops(r, body(r, t), K_BREAK))
    # promoted loops keep their trys
    for (f, inputs) in EH_CASES
        r = IR(first(only(code_ircode(f, (Int,)))))
        lift!(r; profile = :single_exit, promote = true)
        verify(r; profile = :single_exit)
        RegionIR.expand_loops!(r)
        oc = rt_lower(CC.IRCode(r))
        @test isempty(rt_compare(EH_LOG, f, oc, [(x,) for x in inputs]))
    end
end

@testset ":exits: values read after a try leave through its results" begin
    code = first(only(code_ircode(eh_carry, (Int,))))
    r = IR(code)
    st = lift!(r)
    verify(r; profile = :exits)
    @test st.trys == 1 && st.try_carries == 1
    t = only(eh_trys(r))
    y = only(results(r, t))
    # the body yields the call's result; the handler does not complete the try
    call = only(eh_ops(r, body(r, t), RegionIR.K_JL_INVOKE))
    @test only(operands(r, terminator(r, body(r, t)))) == only(results(r, call))
    @test kind(r, terminator(r, handler(r, t))) == K_RETURN
    @test any(op -> any(==(y), operands(r, op)), eh_all(r))
    # from the inner try out through the outer one's label: one operand each
    r = IR(first(only(code_ircode(eh_carry_nested, (Int,)))))
    st = lift!(r)
    verify(r; profile = :exits)
    @test st.trys == 2 && st.try_carries == 2
    outer, inner = eh_trys(r)
    @test encloses(r, body(r, outer), RegionIR.parent(r, inner))
    v = only(results(r, inner))
    blk = RegionIR.owner(r, RegionIR.parent(r, outer))
    @test kind(r, blk) == RegionIR.K_BLOCK
    # the outer body breaks to the label with the inner try's result
    brk = only(op for op in eh_ops(r, body(r, outer), K_BREAK)
               if RegionIR.completed_op(target(r, only(edges(r, op)))) == blk)
    @test only(RegionIR.arguments(r, only(edges(r, brk)))) == v
end

@testset "scoped values" begin
    r = eh_lifted(eh_scoped)
    t = only(eh_trys(r))
    @test length(operands(r, t)) == 1 && (only(operands(r, t))) isa Value
    @test length(regions(r, t)) == 2
    # a body that cannot throw keeps only the scope: no handler
    ir = first(only(code_ircode(eh_scope_only, (Int,))))
    @test any(s -> s isa Core.EnterNode && s.catch_dest == 0, ir.stmts.stmt)
    r = eh_lifted(ir)
    t = only(eh_trys(r))
    @test length(regions(r, t)) == 1
    @test length(operands(r, t)) == 1
    # a literal `nothing` scope (an empty one) is kept apart from no scope: inside it
    # the read sees `EH_SV`'s default, not the caller's value
    @testset "scoped=$scoped" for scoped in (false, true)
        ir = eh_nothing_scope_ir(scoped)
        r = eh_lifted(ir)
        t = only(eh_trys(r))
        @test length(operands(r, t)) == scoped
        scoped && @test (only(operands(r, t))).value === nothing
        orig = CC.copy(ir)
        @static if VERSION >= v"1.12-"
            orig.debuginfo.def = Symbol("hand_built")
        end
        f, g = Core.OpaqueClosure(orig), rt_lower(CC.IRCode(r))
        @test @with(EH_SV => 5, f()) == @with(EH_SV => 5, g()) == (scoped ? 1 : 5)
    end
end

@testset "a body that cannot complete normally" begin
    # the catch dominates the code after the try (here, the loop's back edge); the
    # try has a continuation and the normalization converges
    r = eh_lifted(eh_throwing_body_in_loop)
    t = only(eh_trys(r))
    @test kind(r, terminator(r, body(r, t))) == K_UNREACHABLE
    @test kind(r, terminator(r, handler(r, t))) == K_YIELD
    # `eh_endless` never returns: only the lift and the export are checked
    @test (CC.verify_ir(CC.IRCode(eh_lifted(eh_endless))); true)
end

@testset "handler stacks" begin
    r = IR(first(only(code_ircode(eh_nested, (Int,)))))
    cfg = first(RegionIR.ops(r, ROOT))
    stacks = RegionIR.handler_stacks(r, cfg, RegionIR.julia_enters(r, cfg),
                                     RegionIR.removals(r, RegionIR.julia_leaves(r, cfg)))
    enters = [terminator(r, b) for b in regions(r, cfg)
              if kind(r, terminator(r, b)) == K_JL_ENTER]
    @test length(enters) == 2
    outer, inner = enters
    # the inner try is entered with the outer handler active, its body with both, and
    # each handler with the handlers its try was entered with
    @test stacks[RegionIR.parent(r, inner)] == [outer]
    @test stacks[RegionIR.entry_region(target(r, edges(r, inner)[1]))] == [outer, inner]
    @test stacks[RegionIR.entry_region(target(r, edges(r, inner)[2]))] == [outer]
    @test stacks[RegionIR.entry_region(target(r, edges(r, outer)[2]))] == []
end

# A try whose protected body may throw (printing), with a pop of its exception in that body
# (`body = true`) or in the block both its normal and its exceptional path reach.
function eh_misplaced_pop(body::Bool)
    pop = (Expr(:pop_exception, SSAValue(1)), Nothing)
    ir = build_ir([
        (stmts = [(Core.EnterNode(4), Any)], succs = [2, 4]),
        (stmts = [(Expr(:call, GlobalRef(Base, :println)), Nothing),
                  (body ? (pop,) : ())..., (Expr(:leave, SSAValue(1)), Any)], succs = [3]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(body ? () : (pop,))..., (ReturnNode(7), Int)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(ir; handlers = [4])
    ir.stmts.flag .= UInt32(0)
    return ir
end

@testset "what the lift refuses: $profile" for profile in (:single_exit, :exits)
    # a handler block also reached by ordinary control flow
    thr = (Expr(:call, Core.throw, ErrorException("a")), Union{})
    ir = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 4), Any)], succs = [2, 4]),
        (stmts = [(Core.EnterNode(4), Any)], succs = [3, 4]),
        (stmts = [thr, (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(ReturnNode(1), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(ir; handlers = [4])
    r = IR(ir)
    err = try lift!(r; profile); nothing catch e; e end
    @test err isa LiftError && err.reason === :exceptions
    @test_throws LiftError RegionIR.structurize(ir; profile)
    # with islands allowed, it stays a `cfg` island, as imported
    s = RegionIR.structurize(ir; profile, islands = :allow)
    @test kind(s, first(RegionIR.ops(s, ROOT))) == RegionIR.K_CFG
    @test eh_text(s) == eh_text(IR(ir))
    # a pop in the protected body is refused once the lift has changed the IR: its use
    # index is still right, and the island is the IR as imported
    ir = eh_misplaced_pop(true)
    r = IR(ir)
    RegionIR.useindex!(r)
    err = try lift!(r; profile); nothing catch e; e end
    @test err isa LiftError && err.reason === :exceptions
    @test eh_text(r) != eh_text(IR(ir))
    @test r.useindex !== nothing && isempty(RegionIR.check_useindex(r))
    s = RegionIR.structurize(ir; profile, islands = :allow)
    @test eh_text(s) == eh_text(IR(ir))
    # a pop that the normal path reaches too, after the try, is valid Julia IR (which
    # Julia's lowering never makes), but not in the handler of the try it names
    ir = eh_misplaced_pop(false)
    CC.verify_ir(ir)
    err = try lift!(IR(ir); profile); nothing catch e; e end
    @test err isa LiftError && err.reason === :exceptions &&
          occursin("not in the handler of the try it names", err.message)
    s = RegionIR.structurize(ir; profile, islands = :allow)
    @test eh_text(s) == eh_text(IR(ir))
    # unbalanced handlers: a block reached with and without one
    ir = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(Core.EnterNode(4), Any)], succs = [3, 4]),
        (stmts = [(ReturnNode(1), Any)], succs = Int[]),
        (stmts = [(Expr(:pop_exception, SSAValue(2)), Nothing), (ReturnNode(3), Any)],
         succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(ir; handlers = [4])
    r = IR(ir)
    err = try lift!(r; profile); nothing catch e; e end
    @test err isa LiftError && occursin("unbalanced", err.message)
    # an inner catch that leaves the outer protected body, reads the exception stack and
    # only then pops: valid Julia IR (which Julia's lowering does not make), but the pop
    # cannot move before what precedes it, and after the leave it is not in its handler
    ir = build_ir([
        (stmts = [(Core.EnterNode(6), Any)], succs = [2, 6]),
        (stmts = [(Core.EnterNode(4), Any)], succs = [3, 4]),
        (stmts = [thr, (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(Expr(:leave, SSAValue(1)), Any)], succs = [5]),
        (stmts = [(Expr(:call, eh_stack_depth), Int), (Expr(:pop_exception, SSAValue(2)), Any),
                  (ReturnNode(SSAValue(6)), Int)], succs = Int[]),
        (stmts = [(ReturnNode(-1), Any)], succs = Int[]),
    ], Any[Tuple{}])
    entry_preds!(ir; handlers = [4, 6])
    CC.verify_ir(ir)
    err = try lift!(IR(ir); profile); nothing catch e; e end
    @test err isa LiftError && occursin("not in the handler of the try it names", err.message)
    s = RegionIR.structurize(ir; profile, islands = :allow)
    @test eh_text(s) == eh_text(IR(ir))
    # a leave that does not end its block (Julia's verifier refuses it too): the enter
    # after it would run with the handler still installed
    ir = build_ir([
        (stmts = [(Core.EnterNode(6), Any)], succs = [2, 6]),
        (stmts = [(Expr(:leave, SSAValue(1)), Any), (Core.EnterNode(5), Any)], succs = [3, 5]),
        (stmts = [(Expr(:leave, SSAValue(3)), Any)], succs = [4]),
        (stmts = [(ReturnNode(123), Any)], succs = Int[]),
        (stmts = [(ReturnNode(456), Any)], succs = Int[]),
        (stmts = [(ReturnNode(789), Any)], succs = Int[]),
    ], Any[Tuple{}])
    entry_preds!(ir; handlers = [5, 6])
    err = try lift!(IR(ir); profile); nothing catch e; e end
    @test err isa LiftError && occursin("not followed by a branch", err.message)
end

@testset "upsilons that do not run" begin
    # an upsilon in a dead block, or after a statement that never returns: the phic
    # keeps the others (or none, and the handler does not read it)
    @testset "with $(length(live)) live upsilons" for live in (Any[SSAValue(2)], Any[])
        ir = build_ir([
            (stmts = [(Core.EnterNode(4), Any)], succs = [2, 4]),
            (stmts = [(Core.UpsilonNode(Argument(2)), Int),
                      (Expr(:call, Core.throw, ErrorException("a")), Union{}),
                      (ReturnNode(), Union{})], succs = Int[]),
            (stmts = [(Core.UpsilonNode(7), Int), (ReturnNode(), Union{})], succs = Int[]),
            (stmts = [(Core.PhiCNode(Any[live..., SSAValue(5)]), Int),
                      (Expr(:pop_exception, SSAValue(1)), Nothing),
                      (ReturnNode(isempty(live) ? Argument(2) : SSAValue(7)), Any)],
             succs = Int[]),
        ], Any[Tuple{}, Int])
        ir.stmts.flag .= UInt32(0)
        CC.verify_ir(ir)
        @test isempty(eh_ir_check(ir, [(5,)], [5]))
    end
    ir = build_ir([
        (stmts = [(Core.EnterNode(3), Any)], succs = [2, 3]),
        (stmts = [(Core.UpsilonNode(Argument(2)), Int),
                  (Expr(:call, Core.throw, ErrorException("a")), Union{}),
                  (Core.UpsilonNode(7), Int),
                  (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(Core.PhiCNode(Any[SSAValue(2), SSAValue(4)]), Int),
                  (Expr(:pop_exception, SSAValue(1)), Nothing),
                  (ReturnNode(SSAValue(6)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    ir.stmts.flag .= UInt32(0)
    CC.verify_ir(ir)
    @test isempty(eh_ir_check(ir, [(5,)], [5]))
end

@testset "a handler branch back to the entry block" begin
    ir = build_ir([
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(Expr(:pop_exception, SSAValue(6)), Nothing),
                  (GotoIfNot(Argument(3), 1), Any)], succs = [3, 1]),
        (stmts = [(Expr(:call, eh_tick, Argument(2)), Bool),
                  (GotoIfNot(SSAValue(4), 6), Any)], succs = [4, 6]),
        (stmts = [(Core.EnterNode(2), Any)], succs = [5, 2]),
        (stmts = [(Expr(:call, GlobalRef(Core, :throw), nothing), Union{}),
                  (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(ReturnNode(42), Any)], succs = Int[]),
    ], Any[Any, Int, Bool])
    ir.stmts.flag .= UInt32(0)
    CC.verify_ir(ir)
    raw = CC.copy(ir)
    raw.argtypes[1] = Tuple{}
    @static if VERSION >= v"1.12-"
        raw.debuginfo.def = Symbol("raw")
    end
    expected = Core.OpaqueClosure(raw)
    for backend in BACKENDS
        oc = rt_lower(roundtrip(backend, ir; exceptions = :structured))
        for flag in (true, false)
            EH_NTICK[] = 0
            want = rt_outcome(EH_LOG, expected, 3, flag)
            EH_NTICK[] = 0
            @test rt_outcome(EH_LOG, oc, 3, flag) == want
            @test want.result == (:ok, 42)
        end
    end
end

end
