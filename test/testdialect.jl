# Tests and benchmarks use these kinds to exercise the core without Julia IR.
# Registering the same definitions twice is harmless.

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

# Opaque values cannot be recomputed or discarded.
const K_TEST_OPAQUE = register_kind!(:test, :opaque; operands = [Symbol("args...")],
                                     results = 1)
const K_TEST_EFFECT = register_kind!(:test, :effect; operands = [Symbol("args...")])
const K_TEST_PAIR = register_kind!(:test, :pair; operands = [:a, :b], results = 2,
                                   summary = TEST_PURE)
const K_TEST_SCALE = register_kind!(:test, :scale; operands = [:x], results = 1,
                                    attributes = [:factor => Int], summary = TEST_PURE)

# This token refers to an operation without using any of its results.
const K_TEST_REF = register_kind!(:test, :ref;
                                  operands = [OperandRole(:of; token = true)])
