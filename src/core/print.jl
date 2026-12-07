# The generic printer. It is derived from kind descriptions alone and always shows every
# region an operation owns. A kind's `printer` may replace how its operation line is
# written; the regions are still printed here.
#
#     #4: %5, %6 = core.if %3 :: (Int64, Float64) {
#       ^2:
#         core.yield %1, 2.0
#     } {
#       ^3(%7::Int64):
#         core.break #4(%7, 1.0)
#     }
#
# `%n` is a value, `^n` a region, `#n` an operation; only operations that own regions are
# labelled. A binding reference prints as its name, a literal as `repr` of its object
# (a quoted `GlobalRef` as `quote(M.x)`), an absent input as `#undef`.

function Base.show(io::IO, ::MIME"text/plain", ir::IR)
    print(io, "IR ")
    print_region_header(io, ir, ROOT)
    println(io, " {")
    print_body(io, ir, ROOT, 1)
    print(io, "}")
end

Base.show(io::IO, ir::IR) =
    print(io, "IR(", nops(ir), " operations, ", nregions(ir), " regions)")

function print_region_header(io::IO, ir::IR, r::Region)
    args = arguments(ir, r)
    print(io, "^", r.id)
    if !isempty(args)
        print(io, "(")
        for (i, a) in enumerate(args)
            i > 1 && print(io, ", ")
            print(io, a, "::", type(ir, a))
        end
        print(io, ")")
    end
end

function print_body(io::IO, ir::IR, r::Region, indent::Int)
    for op in ops(ir, r)
        print_op(io, ir, op, indent)
    end
end

function print_op(io::IO, ir::IR, op::Op, indent::Int)
    pad = "  "^indent
    print(io, pad)
    k = ir.op_kind[op.id]
    ki = kindinfo(k)
    if ki.printer !== nothing
        ki.printer(io, ir, op)
    else
        print_op_line(io, ir, op)
    end
    rs = regions(ir, op)
    for r in rs
        print(io, " {\n", pad, "  ")
        print_region_header(io, ir, r)
        println(io, ":")
        print_body(io, ir, r, indent + 2)
        print(io, pad, "}")
    end
    println(io)
end

"""Print `op` without its regions, in the generic syntax."""
function print_op_line(io::IO, ir::IR, op::Op)
    k = ir.op_kind[op.id]
    isempty(regions(ir, op)) || print(io, "#", op.id, ": ")
    res = results(ir, op)
    if !isempty(res)
        join(io, res, ", ")
        print(io, " = ")
    end
    print(io, k)
    ops_ = operands(ir, op)
    for (i, o) in enumerate(ops_)
        print(io, i == 1 ? " " : ", ")
        print_operand(io, ir, o)
    end
    if isterminator(k) && kindinfo(k).terminator == EXPLICIT
        for e in edges(ir, op)
            t = target(ir, e)
            isexit(t) && continue
            print(io, isempty(ops_) && e.k == 1 ? " " : ", ")
            print_target(io, t)
            args = arguments(ir, e)
            print(io, "(")
            for (i, o) in enumerate(args)
                i > 1 && print(io, ", ")
                print_operand(io, ir, o)
            end
            print(io, ")")
        end
    end
    attrs = ir.op_attrs[op.id]
    if !isempty(attrs)
        print(io, " {")
        for (i, (n, a)) in enumerate(pairs(attrs))
            i > 1 && print(io, ", ")
            print(io, n, " = ")
            show(io, a)
        end
        print(io, "}")
    end
    if !isempty(res)
        print(io, " :: ")
        if length(res) == 1
            print(io, type(ir, only(res)))
        else
            print(io, "(")
            join(io, (type(ir, r) for r in res), ", ")
            print(io, ")")
        end
    end
end

function print_target(io::IO, t::Target)
    isentry(t) ? print(io, "^", t.id) : iscompletion(t) ? print(io, "#", t.id) :
                 print(io, "exit")
end

function print_operand(io::IO, ir::IR, o::Operand)
    x = unpack(ir, o)
    if x isa Value
        print(io, x)
    elseif x isa Literal
        y = x.value
        if y isa GlobalRef
            print(io, "quote(", y, ")")
        else
            show(io, y)
        end
    elseif x isa GlobalRef
        print(io, x)
    elseif x isa Absent
        print(io, "#undef")
    elseif x isa Token
        print(io, "token(#", x.op.id, ")")
    end
end
