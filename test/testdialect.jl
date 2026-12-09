# The `test` dialect: arithmetic and effectful kinds with no Julia semantics, for testing
# the core without going through `IRCode`. Included by the tests (through `support.jl`)
# and by the benchmarks; registering it again is a no-op.

using RegionIR: register_kind!, OperandRole

const TEST_PURE = (; removable = true, speculatable = false, repeatable = false,
                   memory = :write)

const K_TEST_ADD = register_kind!(:test, :add; operands = [:lhs, :rhs], results = 1,
                                  summary = TEST_PURE)
const K_TEST_MUL = register_kind!(:test, :mul; operands = [:lhs, :rhs], results = 1,
                                  summary = TEST_PURE)
const K_TEST_LT = register_kind!(:test, :lt; operands = [:lhs, :rhs], results = 1,
                                 summary = TEST_PURE)
const K_TEST_EQ = register_kind!(:test, :eq; operands = [:lhs, :rhs], results = 1,
                                 summary = TEST_PURE)
# a fresh value nothing else can compute; never removed
const K_TEST_OPAQUE = register_kind!(:test, :opaque; operands = [Symbol("args...")],
                                     results = 1)
# an observable effect with no result
const K_TEST_EFFECT = register_kind!(:test, :effect; operands = [Symbol("args...")])
# two results from one operation
const K_TEST_PAIR = register_kind!(:test, :pair; operands = [:a, :b], results = 2,
                                   summary = TEST_PURE)
# an operation with an attribute
const K_TEST_SCALE = register_kind!(:test, :scale; operands = [:x], results = 1,
                                    attributes = [:factor => Int], summary = TEST_PURE)
# an operation that refers to another without using a value of it
const K_TEST_REF = register_kind!(:test, :ref;
                                  operands = [OperandRole(:of; token = true)])
