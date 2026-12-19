# Public API

RegionIR exports no names. Qualify calls as `RegionIR.walk` or import
specific names with `using RegionIR: walk, kind`. In the REPL, use
`?RegionIR.walk` for signatures and examples.

RegionIR also extends two Base functions. `insert!(ir, pos, kind, operands...)`
inserts an operation. `parent(ir, op)` returns its containing region.
Use `RegionIR.replace!` explicitly to avoid confusion with `Base.replace!`.

## Handles and positions

[Reading the IR](emitters.md#handles)

| Name | Description |
|---|---|
| `IR` | operations, regions and SSA values for one function |
| `Op` | operation handle |
| `Value` | SSA value handle for an operation result or region argument |
| `Region` | region handle |
| `ROOT` | outermost region of the function |
| `Use` | operand occurrence, addressable by role with `Use(ir, op, role[, i])` |
| `Edge` | edge at a given position on a terminator |
| `Target` | region entry, operation completion or function exit |
| `OpMap` | typed side table keyed by operations |
| `ValueMap` | typed side table keyed by SSA values |
| `Position` | insertion point |
| `before` | the position just before an operation |
| `after` | the position just after an operation |
| `at_start` | the position at the start of a region |
| `at_end` | end of a region, including the position for a new terminator |

## Operands

[Reading the IR](emitters.md)

| Name | Description |
|---|---|
| `Literal` | Julia object used as an operand |
| `Absent` | an input that a path does not define |
| `Token` | reference to an operation by identity |
| `Cell` | type of a handle to an exception cell holding values of type `T` (`Cell{T}`) |

## Reading

[Reading the IR](emitters.md), [Operation catalog](kinds.md)

| Name | Description |
|---|---|
| `kind` | an operation's kind |
| `Kind` | operation kind identified by dialect and name |
| `@k_str` | constant kind such as `k"core.if"` |
| `isterminator` | whether a kind ends a region |
| `ownsregions` | whether a kind owns regions |
| `operands` | an operation's operands, all or by role |
| `operand` | operand at a `Use` or in a named role |
| `results` | an operation's results |
| `result` | an operation's only result |
| `attributes` | an operation's attributes |
| `flags` | an operation's flags |
| `regions` | the regions an operation owns |
| `region` | region selected by role |
| `owner` | the operation that owns a region or a target |
| `encloses` | whether the first region contains or equals the second |
| `arguments` | region parameters or edge arguments |
| `ops` | operations in order, including the terminator |
| `terminator` | a region's terminator |
| `first_op` | a region's first operation |
| `next_op` | next operation in the region |
| `prev_op` | previous operation in the region |
| `walk` | visits nested operations in preorder |
| `isalive` | whether a handle still refers to a live entity |
| `def` | definition of a value as a `ResultOf` or `ArgumentOf` |
| `ResultOf` | defining operation and result index |
| `ArgumentOf` | defining region and argument index |
| `defining_op` | operation that produced an operand, or `nothing` |
| `def_region` | region containing a value's definition |
| `type` | a value's type |
| `isequivalent` | whether two operations or IRs have the same structure |
| `structural_hash` | hash of an operation's or IR's structure, consistent with `isequivalent` |

## Control

[Reading the IR](emitters.md#control)

| Name | Description |
|---|---|
| `edges` | a terminator's edges |
| `target` | an edge's target |
| `entry` | the target that starts a region |
| `completion` | the target that ends an operation |
| `function_exit` | the target that leaves the function |
| `isentry` | whether a target is a region's entry |
| `iscompletion` | whether a target is an operation's completion |
| `isexit` | whether a target is the function exit |
| `entry_region` | region entered by a target |
| `completed_op` | operation completed by a target |
| `signature` | values bound on arrival at a target |
| `transfers` | every control transfer of an IR |
| `incoming` | every transfer into a target |
| `transfer` | control transfer for an edge |
| `Transfer` | source, target and inputs of one control transfer |
| `bindings` | pairs of destination values and supplying uses, with `nothing` for owner-produced values |
| `source_op` | operation that initiates a transfer |
| `left_trys` | protected bodies exited by an edge, innermost first |
| `cell_content` | type of the values stored in a cell |

## Uses

[Writing a pass](passes.md)

| Name | Description |
|---|---|
| `uses` | every occurrence of a value as an operand |
| `users` | distinct operations that use a value |
| `nuses` | how many uses a value has |
| `token_uses` | the operands that name an operation by token |

## Editing

[Writing a pass](passes.md#the-editing-model)

| Name | Description |
|---|---|
| `replace!` | changes an operation in place, or forwards its results and erases it |
| `setoperand!` | sets the operand at a `Use` |
| `replace_uses!` | substitutes values at all their uses simultaneously |
| `erase!` | removes operations or slots and their supplying operands |
| `move!` | moves an operation |
| `move_body!` | moves a region's operations except its terminator |
| `clone!` | copies an operation or a region's body, within an IR or into another |
| `redirect!` | sends an edge to another target |
| `add_input!` | adds a slot to a target and feeds it on every transfer |
| `settype!` | sets a value's type |
| `redefined!` | drops facts derived from a value's previous definition |
| `setattributes!` | sets some of an operation's attributes |
| `batch!` | defers debug verification until a group of edits finishes |
| `DEBUG` | whether an IR verifies itself after every edit |
| `verify` | checks IR structure, layer rules and optionally a profile |
| `VerifierError` | exception raised by `verify` for invalid IR |

## Effects

[Writing a pass](passes.md#effects)

| Name | Description |
|---|---|
| `effects` | summary of an operation's observable behavior |
| `removable` | whether an operation may be erased when its results are unused |
| `speculatable` | whether an operation may run where it did not before |
| `interferes` | whether two operations may conflict through memory |
| `evaluated` | whether the operand requires evaluation at the point of use |

## Passes

[Writing a pass](passes.md#built-in-passes)

| Name | Description |
|---|---|
| `dce!` | eliminates dead operations and unused slots |
| `cse!` | reuses a visible equivalent computation |
| `licm!` | moves loop-invariant operations out of loops |
| `rewrite!` | applies rules until the IR stops changing. Throws if the rewrite count exceeds the limit. |
| `RewriteRule` | rewrite pattern and action |
| `@rewrite` | defines a rule with a replacement template |
| `@rewriter` | defines a rule with a callback |

## Dialects

[Adding a dialect](dialects.md)

| Name | Description |
|---|---|
| `register_kind!` | registers a kind |
| `OperandRole` | one entry of a kind's operand list |
| `RegionOwner` | describes implicit control flow and argument passing |
| `setlayer!` | installs verification rules for a type system |
| `layer_problems` | reports violations of layer-specific rules |
| `check_clone` | decides whether a layer allows `clone!` to copy code |

## Building IR

[Adding a dialect](dialects.md#registering-a-kind)

| Name | Description |
|---|---|
| `Builder` | inserts operations at a position |
| `add!` | inserts an operation |
| `value!` | inserts a single-result operation and returns its result |
| `build!` | inserts an operation that owns regions and fills them |
| `region_builders` | returns one builder per owned region |
| `return!` | inserts `core.return` |
| `if!` | inserts `core.if` and fills its arms |
| `loop!` | inserts `core.loop` and fills its body |
| `yield!` | inserts `core.yield` |
| `break!` | inserts `core.break` |
| `continue!` | inserts `core.continue` |
| `unreachable!` | inserts `core.unreachable` |

## The Julia layer

[Import from Julia](julia.md#import) and [export with `Core.Compiler.IRCode(ir)`](julia.md#export)

| Name | Description |
|---|---|
| `structurize` | imports and verifies Julia IR in a chosen profile |
| `code_structured` | pairs the IR of each matching method with its inferred return type |
| `ImportError` | Julia IR that cannot be imported |
| `LiftError` | control flow a lift cannot structure |
| `JuliaInfo` | inference facts and metadata preserved on import; `IR(JuliaInfo, argtypes)` creates an empty IR with Julia semantics |
| `julia_info` | an IR's `JuliaInfo` |
| `lattice` | a value's inference lattice element |
| `known_constant` | returns `Some(x)` for a known constant, otherwise `nothing` |
| `operand_type` | type of the value an operand produces |
| `callee` | statically known function of a call, wrapped in `Some`, or `nothing` |
| `statement` | reconstructs the Julia statement for an operation |
| `hasstatement` | whether a kind has a Julia statement form |
| `source_location` | source frames for an operation |
| `SourceLocation` | one frame of a source location |
| `promote_loops!` | promotes loops to `scf.for` and `scf.while` |
| `expand_loops!` | turns `scf.for` and `scf.while` back into `core` control flow |
| `exclusive_loops!` | makes every counted loop exclusive and signed |
| `form_ifelse!` | turns the `:exits` lift's guards into `if`/`else` |
| `inline!` | copies a Julia function's body and returns its value |

## Loop edits

[Writing a pass](passes.md#carry-state-through-a-loop)

| Name | Description |
|---|---|
| `add_carry!` | adds a loop-carried value to an `scf.for` |
| `add_payload!` | extends the condition payload of an `scf.while` |
| `add_loop_state!` | threads additional state through a loop |
