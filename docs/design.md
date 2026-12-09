# RegionIR: design

This is the design of the package: why it exists (§1), what was decided against the
alternatives (§2), and the design itself (§3). How to use it is in the manual: the
[kind catalog](kinds.md), [reading the IR](emitters.md), [writing a pass](passes.md),
[adding a dialect](dialects.md), [the Julia layer](julia.md) and the
[migration from IRStructurizer](migration.md). The source cites the sections of this file
as "docs/design.md §3.x".

## 1. What is wrong with IRStructurizer's IR, with evidence

IRStructurizer turns Julia `IRCode` into nested structured control flow
(`StructuredIRCode`: `Block`s holding `Expr` statements and `IfOp`/`ForOp`/`WhileOp`/
`LoopOp`/`TryOp` structs). Six packages build on it: cuTile.jl, MLIRKernels and
cutile-triton (NVIDIA Tile IR / MLIR), WasmCodegen.jl, SynchJulia.jl (C), IRON.jl (MLIR).
It was built as a structurizer and its IR grew by accretion. Four problems are
structural. The numbers are from Julia 1.13 and IRStructurizer 0.8.1.

**1. Early exits are encoded as data, which multiplies the IR.** The lift follows MLIR's
CFGToSCF. A loop may only be left through its own exit and a merge point may only be
reached from the end of an `if`, so a `return` inside a loop, a shared continuation, or a
multi-exit loop is rewritten into an integer discriminator plus every live value,
threaded outwards through each enclosing `IfOp` as tuple results that are read back with
`getfield` (a `return` directly in an `if` arm outside any loop is kept as is):

| function | `IRCode` stmts | phi edges | structured stmts | result `getfield`s | exit values | `undef` among them |
|---|---:|---:|---:|---:|---:|---:|
| `JuliaSyntax.parse_call_chain` | 7,816 | 882 | 27,662 | 20,205 | 40,403 | 17,183 |
| `JuliaSyntax.parse_string` | 3,441 | 478 | 7,849 | 4,792 | 9,607 | 3,771 |
| `Base.tryparse_internal` | 926 | 119 | 1,235 | 413 | 817 | 243 |

One `IfOp` in `parse_call_chain` has 411 results, and 442 of its 538 loop carries start
out `undef`. A 56-statement search loop with two early `return`s becomes about 110
statements. WasmCodegen measured `wasm-opt` running 13 times longer on this output until
it added three aliasing rules of its own; SynchJulia hit a MISRA checker timeout from the
same cause. Wasm and C both have real early exits and do not need the encoding at all.

A prototype of the alternative nests blocks by the dominator tree and keeps exits as
exits. On 2,368 inferred Base and JuliaSyntax methods (141,668 statements, 128,651 uses
checked, none irreducible, 80 with exception handling skipped) every use stays lexically
visible from its definition without any added value. For `parse_call_chain` the skeleton
has about 8.3k operations and 868 assigned branch payloads, against 27,662 statements and
40,403 exit-value slots in IRStructurizer's form.

**2. Queries are linear, so passes are quadratic.** `def(sci, v)` scans every statement:
0.57 ms per call at 2k statements, 33 ms at 104k. `users` walks the whole tree. Each
`insert_before!` and `delete!` shifts four vectors and rewrites a position dictionary for
the rest of the block. There is no maintained use information, so cuTile keeps its own
and MLIRKernels' copy recounts uses with a full walk per query.

**3. Statements have no uniform shape.** A statement is an `Expr`, a `PiNode`, an
`UpsilonNode`, a bare value, or one of five op structs; operands live in `Expr.args`,
struct fields and vectors; terminators sit outside the statement list with no id and no
source location; values are `SSAValue`, `Argument` or `BlockArgument` in three
namespaces, and a literal `1` sits next to them untagged. Every consumer-visible bug
class in IRStructurizer's history follows from that:

| Bug class | IRStructurizer PRs / issues | Removed by |
|---|---|---|
| per-node dispatch tables drift apart (`walk_uses!`, `_references`, `operands`, `check_stmt_uses!`, substitution) | #33 #57 #65 #84 | one operand schema per kind (§3.3) |
| literal `1` vs `SSAValue(1)`, `1 == 1.0`, hashing literals | #66 | tagged operands, constants interned by `===` (§3.2) |
| `BlockArgument` id collisions | #4 #26 | one value namespace (§3.1) |
| positional carry / result / arity mismatches, silent miscompiles | #53 #71 #94 #95 | destination signatures checked on every edge (§3.5) |
| stale handles and index snapshots after a move | #37 | stable ids, index kept current (§3.6) |
| results as `Tuple` + `getfield`, renumbered by DCE | all six consumers | native multi-result operations (§3.1) |

On a synthetic generic-call workload (10k and 1M statements) a flat representation makes
callee-pattern scans 17 to 30 times faster and bulk renaming 6 to 8 times faster than
`Expr` in a `Vector{Any}`; use counting is tied at 10k and 2.2 times faster at 1M. Bytes
per statement: 103 for the `Expr` statement column, 56 to 66 flat, 109 to 133 with a
reverse use index attached.

**4. The reusable parts live downstream.** cuTile carries about 2.5k lines of generic
infrastructure: a use-tracking rewriter with listener hooks, a greedy `@rewrite` pattern
driver, DCE that prunes dead carries and results, CSE, LICM, a forward dataflow
framework, helpers to add carries and results. MLIRKernels vendored 1.7k lines of it; the
copy has drifted and still contains an in-place rewrite mode that cuTile removed as a
miscompile. WasmCodegen, SynchJulia and IRON only read the IR, and each re-derives use
counts, defining blocks, value keys and parallel-copy ordering by hand.

## 2. Decision and alternatives

**Build a new IR package, implemented independently, on the semantic model of Julia's
UnifiedIR proposal, with a mutation model made for downstream compilers.** It contains
everything: the IR and its editing API, the Julia importer and exporter, the structurizer
and the pass library. Its output is structured by default.

It is a new package with a new UUID, not IRStructurizer 1.0, because consumers share
environments: the `DyadWasm` and `dyad-wasm-proof` environments load SynchJulia and
WasmCodegen together, each depending on IRStructurizer. Under one UUID both would have to
port in the same release; with two packages each ports on its own schedule, and the new
package can load IRStructurizer 0.8 in its tests as the oracle. The core is kept free of
`Compiler` so it can be split into its own package later, but it is not split now: nobody
uses the core without the Julia importer.

JuliaLang/julia#62334 ("Unify all our various IR data structures into one") proposes
`UnifiedIR`: a region-based, dialect-aware IR meant to replace `CodeInfo`, `IRCode` and,
by name, IRStructurizer's `StructuredIRCode`. Its design document is the best statement
of where Julia's IR could go, and §3 follows it wherever it does not conflict with what
consumers need. The pull request is an unreviewed draft that has stalled.

Rejected:

- *Harden the current IR* (flat storage, maintained uses, a target on `BreakOp`).
  Cheapest, but keeps heterogeneous statements and the drift-prone tables, and offers
  nothing to upstream.
- *Adopt the UnifiedIR package.* It has no dependencies and its tests pass on Julia 1.12
  through nightly, so this is possible. But it has no entry from `IRCode` with phis (its
  structurizer takes slot-form `CodeInfo`, refuses loop headers with block arguments and
  multi-exit loops, and leaves the rest unstructured); use-def is always a scan; dialects
  cannot own regions, so there is no counted loop; its verifier accepts mismatched
  `result` and `break` arities; a region owned by a foreign kind is silently dropped by
  the printer; and its three layout states with renumbering at `compact!` are tuned for
  Base's scan-heavy passes. Building on it means owning someone else's stalled prototype.

What this offers upstream: a working `IRCode` importer, a complete structurizer in two
flavours, the typed-exit verifier rules, and a consumer-tested answer to three questions
the UnifiedIR design leaves open (native multi-results, foreign region owners, the cost
of early exits). The claim is "the same semantic model, independently implemented, with
extensions"; it is not an interoperable subset (flag bits, the exception handler's form
and exit spellings differ, and UnifiedIR has closures, floating layout and further cell
kinds that are out of scope here). A converter, which does not exist, is what would make
interoperability testable.

## 3. Design

### 3.1 Identities

Three handles, each a 32-bit integer wrapper, meaningful only with their `IR`:

- `Op`: an operation. Terminators are operations too, so they have an id, a source
  location and a place in the order.
- `Value`: an SSA value. Its definition is either result *k* of an operation or argument
  *k* of a region. Function arguments are the root region's arguments. There is no other
  kind of value and no aliasing in the public model.
- `Region`: an ordered list of operations with arguments, ending in exactly one
  terminator. Regions are owned by an operation, except the root.

An operation has zero or more results. A Julia call returning `Tuple{A,B}` has one result;
an `if` joining an `A` and a `B` has two. Results keep their `Value` id when a sibling
result is removed. Ids are never reused within an `IR`: an erased operation leaves a
tombstone. There is no public compaction; if it is ever needed it returns a new `IR` and a
remap. A lift packs the private operand and result pools when it ends; positions in them
are not handles. Consequence: a side table keyed by `Op` or `Value` stays valid for the
life of the `IR`, which is what extension data uses (`OpMap{T}`, `ValueMap{T}`: dense
vectors with a default). Handles of one kind compare with `isless`: the order is
deterministic for the handles of one `IR`, so a pass can sort them, and means nothing else
(not dominance, not source order, nothing across two `IR`s).

### 3.2 Operands

An operand is one of: a `Value`; a literal (any Julia object, interned by `===`); a
binding reference (`GlobalRef`); *absent* (an input this path does not define,
IRStructurizer's `Undef`); or, in a role declared for it, a *token* naming an operation
(§3.3). Quotation is preserved: a quoted `GlobalRef` or a quoted
`SSAValue` is a literal, never a binding reference or a use, and export restores the
quoting it found. Control targets and attributes are not operands and never show up when
iterating value operands. Attributes are a named, typed group per kind (the `inclusive`
flag of a counted loop, the type of a `pi`, an `invoke` target), replacing cuTile's habit
of appending them to call arguments.

Every SSA occurrence, including each argument on a control edge, is exactly one editable
use.

An absent input (`Absent`) means that this path supplies no definition for the slot: an
edge whose predecessor defined nothing for it (Julia's phi without that edge, which export
restores). It is not a value and not "any value": where the slot is observed on that path
(`@isdefined`, a read that throws `UndefVarError`), the program says what happens. A pass
may replace a slot by its one defined input only where that is proved: where the lift
built the padding itself and knows no path that supplies none observes the slot, or where
it shows that every use that observes the slot is reached only from a defined input (a
guarded projection: the loop that reads the counter Julia's `iterate` leaves undefined for
an empty range is entered only where the range is not empty). That the defined inputs are
one value or plain literal, visible at every use and claiming no more than the slot
(`aliasable`), makes the replacement valid there; it does not prove the guard. Removing a
slot that nothing reads (`dce!`) removes its inputs with it, so an emitter whose target
needs a value on every edge (MLIR's `scf.yield`) needs a filler only for a slot it keeps,
and then only where it can show the filler is never observed; otherwise it keeps the
undefined state its target can express, or refuses (IRON runs `dce!` and refuses what
remains; cuTile's `forward_if_projections!` proves its guard by the loop it feeds).

One public spelling. Every public operand boundary reads and writes the same forms:
`Value | Literal | GlobalRef | Absent | Token`. `operands(ir, op)`, `operand(ir, use)` and
the arguments of an edge are lazy views that decode one packed word per index; what a
pass reads it can hand straight back to an edit, a builder or a rewrite binding. The
packed word stays in storage and in the package's own hot loops and is not public.
Unwrapping a literal is the last step of an emitter, not a second spelling inside passes:
the Julia layer's `statement(f, ir, op)` hands each operand in its tagged form to the
emitter's `f` (the default `f` unwraps literals and refuses a `Token`: a token names an
operation, the try or enter a `pop_exception` restores, the upsilons of a `phic`, for
which `IRCode` has an `SSAValue` only the caller can name; an `f` that names it gets
`Expr(:pop_exception, f(token))`), and `known_constant` answers "is this a constant, and
which" for every public form within the IR's worlds (`Some(nothing)` is a constant
`nothing`). A quoted `GlobalRef` is a `Literal`, a binding read is a bare `GlobalRef`, so
an operand cannot be passed around as a plain object without losing that.

### 3.3 Kinds and dialects

A kind is a namespaced integer (`julia.call`, `scf.for`, `tile.mma`). Registering a kind
supplies one description: operand roles and arity, result signature, attributes, owned
regions, whether it is a terminator, default effects. Traversal, substitution, the use
index, verification and the generic printer are derived from that description and from
nothing else. The printer always shows every owned region. A payload that embeds a `Value` without declaring it must fail to register
or import, with the offending head and source location.

Per-kind data lives in tables indexed by kind. Loading a dialect adds rows and invalidates
no compiled code. Behaviour that depends on a Julia callee (effects of an intrinsic, a
folding rule, a target lowering) is keyed by the callee's identity within a dialect or
compilation context, not by methods on `typeof(f)`.

Dialects in this package:

- `core`: `if`, `loop`, `block`, `cfg`, `try`, the exits of §3.5, cells (§3.9).
- `scf`: `for` and `while`, built on the same region-owner interface a foreign dialect
  would use (§3.5).
- `julia`: `call`, `invoke` (keeping its target), `new`, `splatnew`, `foreigncall`, `pi`,
  and one codec per remaining `Expr` head that says which arguments are executable
  operands and which are literal or structural fields. A head without a codec is a
  located import error, not a guess. Exception-handling statements in unstructured form
  live here until the lift (§3.9) structures them: `enter` is a terminator with a normal
  successor and an optional handler successor (a scope-only `enter` has none); `leave`,
  `pop_exception`, `the_exception`, `upsilon` and `phic` are operations. A `phic` names
  `upsilon`s that need not dominate it, so that reference is a declared *token* role with
  its own Julia-specific verification: not an SSA use, not subject to visibility, but
  visible to traversal, cloning and erasure.
- (`test`, the arithmetic and effectful kinds with no Julia semantics that the tests of
  the core build IR with, lives in the tests: `test/testdialect.jl`.)

A kind may register a `check` that the verifier runs, for what the schema cannot say
(which terminator ends each region, where a terminator may appear, a literal step). Only
`verify` runs kind checks, each on an operation once that operation's own structural checks
have passed (its schema, operands and edges; what its regions hold may not be checked yet),
so a check that reads beyond its operation guards what it reads. A core dialect does not interpret the type column: a rule about
types (the bounds of an `scf.for` agreeing with its induction variable, Julia's placement
of `pop_exception`) is a layer check (`layer_problems`) that `verify` runs on well-formed
IR. Payloads are searched for handles when first given to the IR, and `verify` searches
again those that reach a mutable object.

The roles a kind declares are how its parts are read: `operand(ir, op, :cond)`,
`operand(ir, op, :upper)`, `operands(ir, op, :init)` (a fixed role gives one operand, a
variadic one a view), and the same for the regions a client tells apart
(`region(ir, op, :then)`); ordered `regions` stays for iteration. Unknown names and wrong
cardinality throw; duplicate names fail at registration. It is one mechanism for every
dialect, a foreign one included, and replaces positional access (`operands(ir, op)[1]`)
and per-kind accessor functions. A question with preconditions is a query, not a role.

The roles this package's kinds declare: a Julia call, `invoke` and `invoke_modify`
`:callee` then `:args...` (the invoke target stays an attribute), so a pass reads a call's
arguments as `operands(ir, op, :args)` like those of a consumer's own call kinds (cuTile's
`tile` kinds declare `args...`); `if` `:cond` and regions `:then`, `:else`; `loop`
`:init...`; `scf.for` `:lower`, `:upper`, `:step`, `:init...`; `scf.while` `:init...` and
regions `:before`, `:after`; `scf.condition` `:cond`, `:payload...`; `yield`
`:values...`; `return` `:value`. `scf.for`, `loop` and `block` name their one region
`:body` (the first argument of an `scf.for` body is its induction variable, which the loop
produces). `try` names `:body` and an optional `:handler`: registration takes
`min_regions`, after which named regions are optional, as `min_edges` does for edges;
`region` of an absent optional region throws, so a reader of a try asks
`length(regions(ir, t))` first.

A kind registered by another package is a compile-time constant in that package: kinds are
numbered by a hash of their qualified name, so `k"tile.x"` needs no table lookup and
survives precompilation. `layer_problems` is the documented extension point by which a
consumer adds its own verifier rules (cuTile's tile rules).

### 3.4 Storage and order

Flat: struct-of-arrays columns indexed by `Op` (kind, operand range into a shared pool of
tagged words, flags, location, parent region, previous and next in region) and by `Value`
(type, definition). The packing, the pool layout and the index layout are private.

Order is a doubly linked list per region, so the links an insert, erase or move changes
are O(1), and they take
effect immediately; an operation can move between regions and keep its id. Order queries
use a per-region numbering that is recomputed on demand. Incremental order keys are added
only if a rewrite workload shows the renumbering; they would relabel one region at a time,
never the function.

### 3.5 Regions, visibility, control destinations

Visibility is lexical: a value can be used at an operation if its defining region is an
ancestor of (or the same as) the use's region and the definition comes first. An
operation's own results are not visible inside its regions. Outer values are used
directly inside nested regions; nothing is passed in unless a control transfer supplies
it. Inside a `cfg` operation, visibility between its blocks is ordinary dominance.

All control transfer goes through one abstraction. A terminator has *edges*; an edge
names a *target* and carries arguments; a target has a *signature*, an ordered list of
typed slots, each of which may bind a `Value`. Targets are:

| Target | Reached by | Its slots bind |
|---|---|---|
| entry of a `cfg` block | `br`, `condbr` | the block's arguments |
| entry of an owned region | its owner (an `if` choosing an arm, a loop starting, a `try` entering its body) | the region's arguments |
| re-entry of a loop | `continue` | the loop body's arguments |
| completion of an operation | `yield` (own owner), `break` (any enclosing operation) | the operation's results |
| function exit | `return` | nothing |

`unreachable` has no edge. Every executable region entry is a target, and `incoming`
reports the owner's entry transfer as well as terminator edges; for each slot it says
which operand is forwarded or that the owner produces the value. Arity must match exactly
on every reachable transfer. Type compatibility is a separate check defined by the
dialect: the Julia layer accepts what inference accepts for a phi (an incoming value may
be wider than the phi's type; an emitter whose conversion to the slot's type can fail
converts such a value only where it is defined and of the slot's type, and leaves the slot
undefined otherwise, as Julia's code generator does for a phi: WasmCodegen's
`narrowed_value!`), and a `pi` is inserted on an edge only where a refinement is justified
there, never just to make types line up. An arm that returns contributes nothing to an
`if`'s results. A loop's carry types join the initial and back-edge inputs and are
independent of its result types. The exit kinds are sealed in `core`: a dialect cannot add
a new way to leave a region, so "can this region be left early" is always answerable by
scanning for core kinds.

Operations that own regions also describe the transfers no terminator shows: entry into
the first region, dispatch into the arms of an `if`, a counted loop skipping its body.
The region-owner interface, registered with the kind, answers: which targets can follow
entry to the operation and the end of each owned region; which operand slots are
forwarded to which target slots; and which region arguments the operation produces itself
(a `for` induction variable). Generic passes (dead-input pruning, dataflow, the verifier)
use only this interface. MLIR's `scf.while` is the test case: its condition terminator
forwards values either to the body's arguments or to the results, and the two signatures
may differ.

A `loop` is a label with a re-entry target: entering runs its body once, `continue` runs
it again. Code that follows the loop in the source may sit inside the loop region when
the loop header dominates it (§3.8). Being in a loop's region therefore does not mean
"runs repeatedly". Analyses that need what runs repeatedly compute the natural loop of the
header from the `continue` edges (and, for `scf.for`/`scf.while`, from the transfers back
through their owner); the package keeps none in `src` (the tests keep one,
`test/support.jl`), and LICM asks only whether an operation is a loop.

`incoming(ir, target)` and `transfers(ir)` (every transfer in one walk) report the owner's
entry transfers as well as terminator edges; on verified IR, `transfers` grouped by target
equals `incoming`.

`signature(ir, target)` is a view of the values the target binds (a region's arguments,
an operation's results, nothing for the function exit); `def(ir, v)` is its inverse, and
a value, unlike a position, still names the same thing after an earlier slot is removed.
So there is no public `Slot` type: inputs are removed by naming the values they bind. A
`Transfer` carries its source (`source_op`), its target and, per value of the target's
signature, the `Use` that supplies it or `nothing` where the owner produces it. An
occurrence stays distinguishable: two edges of one terminator to one target can carry
different rows, two successors of an `scf.condition` share operand uses, and a slot the
owner produces has no supplying use (which is not an `Absent` operand). What a region
owner registers (`entry_successors`, `region_successors`, `entry_operands`, `produced`,
`reentry`) is the contract of a dialect author, documented as such; the queries derived
from it are internal; neither is what a pass or emitter calls.

Cost: an explicit terminator's `edges`, `target` and `signature` allocate nothing (8 ns
per edge). What goes through an owner's callbacks does: the callbacks are untyped fields,
so each call boxes its arguments and answer (an owner-directed `edges` + `target` takes
about 194 ns and 112 B per edge; `incoming` on a region entry walks its owner's subtree,
1-10 µs). `transfers` and `incoming` return a vector of `Transfer`s, each with an
`inputs` vector (63-85 ns and 150-224 B per operation). Typing the callbacks would
redesign the owner dispatch and waits for a consumer that feels it. There is no query
grouped by source (`transfers(ir, op)`): the callers (a dataflow analysis, a forwarding
pass) group by target. An `scf.while` stays the test of the vocabulary: its after-region
arguments and its results are bound by the same condition payload, and its before-region
arguments may differ from both.

Exception transfer stays implicit: any operation that may throw inside a protected
region can reach the handler. No edge is allocated per throwing operation.

### 3.6 Editing and the use index

The editing model is the one every production IR uses (LLVM, MLIR, B3, Cranelift,
Julia's `IRCode`, and UnifiedIR for its plain edits): **primitives keep the storage
consistent, `verify` checks the IR, and passes verify when they are done.**

There is one mutation layer. The lifts, the passes in this package and consumers all edit
through the same primitives; nothing writes the columns directly outside `src/core/`. A
primitive does bookkeeping (order links, definition links, edge rows, the use index when
there is one) and checks eagerly only what protects storage or follows from its own
arguments:

- handles are live and cursors in bounds (that a handle belongs to this `IR` is the
  caller's precondition: an id is only a number);
- the kind's schema: operand roles and count, result and region counts, attributes;
- an explicit edge carries as many arguments as its target has slots;
- an operation is erased only when nothing outside it uses a value defined by it or
  inside it (results, and the arguments and results of everything nested) or names it or
  a nested operation by token; the answer is the same whether or not the use index was
  built before (the first `erase!` builds it; a bulk erase checks the boundary of the
  whole dead set once);
- a move does not put an operation inside itself; a region keeps one terminator, last;
- an explicit edge stays inside the operation whose target it names (the function exit
  aside), so every edge to a target is found inside that operation and goes when it is
  erased; which enclosing targets an edge class may name is `verify`'s. A builder's edges
  are checked by `verify`; before a signature edit, replacement or erase touches a target,
  edges a builder made to it must be inside its operation and fit it.

A primitive that fails one of these throws and leaves the IR logically as it was (what is
linked, bound and indexed; an interned literal or a consumed id may remain). Nothing else
is checked at edit time: not visibility, not dominance, not kind checks, not types. There
is no rollback, no global or per-IR check level, and no "claim" check.

`verify(ir; profile)` is the check for everything else. The package's own passes and lifts
call it where callers rely on valid structure (`structurize` verifies the IR it returns)
and tests call it after every pass. A debug switch (per `IR`) runs `verify` after every
primitive and throws at the first edit that leaves the IR invalid; tests and the fuzzer
turn it on to attribute a failure to an edit; the invalid IR is left as it is for
diagnosis. An edit that is expected to be invalid for a moment (a rewrite in several
steps) runs inside one scope that defers that check to its end; the same scope is what
the lifts use for their bulk surgery. The scope defers verification only: the eager
checks above still apply inside it, so surgery that changes a target's signature and its
incoming rows goes through the coupled edits below (the private writers of the lifts are
the exception: one that grows or empties a signature, the multiplexer moving block
arguments to itself, normalization adding arguments to a latch, or the single-exit lift
giving an `if` its results after building the arms that yield them, leaves the rows into
it as they were, and the pass rewrites each row before its `batch!` ends; nothing reads
transfers into that target in between), and a region under construction may lack its
terminator only until the scope ends. That scope is the only bracket.

Coupled edits stay atomic by construction, not by undo: `add_input!` and the removal of inputs
(`erase!(ir, ops; inputs)`) plan the new binding and the new argument row of every incoming transfer against one
state (the callbacks that supply values only read the IR), fail if an affected transfer
is malformed, then write. A dialect supplies the edit where slots are coupled (an
`scf.for` carry changes the initializer, the body argument, the yield operand and the
result together). A dead cycle (a loop argument feeding an operation whose only use is
the back edge) is removed by one bulk erase of operations and slots, which checks that
nothing outside the set uses them.

`uses`, `users` and `nuses` are answered from a reverse index that is built by one scan on
first request and then maintained by every primitive. A read-only emitter that never asks
pays nothing. The index covers edge arguments. `uses(v)` enumerates occurrences (both
slots of `f(x, x)`); `users(v)` returns distinct operations. Replacing all uses is
proportional to the number of uses.

An `IR` is used by one task at a time, its queries included: a query may build the use
index and remember binding facts (`known_constant`, `callee`). A consumer that shares an
IR between tasks has them take turns (WasmCodegen's IR cache holds a lock).

Handles (`Op`, `Value`, `Region`) stay valid for the life of the `IR`. A `Use(op, i)` or
an `Edge(op, k)` names a position and expires when that operation's operands or edges
change: worklists keep handles and look positions up again. Iteration: erasing the
operation being visited is allowed in `ops` and in `walk` (which then skips what was
nested in it). Nothing else is promised: the traversal holds the next sibling while the
callback runs, so an operation inserted right after the current one may be skipped, and
erasing or moving the next one or an ancestor is not allowed. A pass that mutates more
freely iterates a snapshot and asks `isalive` (public). An expired view stays memory-safe:
it reads the pool as it is now or throws a `BoundsError`.

Replacing keeps identity (Cranelift's `dfg.replace`, UnifiedIR's `replace_stmt!`,
`IRCode`'s statement assignment and B3 all do). `replace!(ir, op, kind, operands...)`
changes the instruction in place and returns the same `op`: it keeps its position, its
location, its regions where the new kind owns the same number (changing the region
footprint is separate surgery), and its result ids when the result count matches, with
the new types and none of the old derived facts, flags or call info. Side tables and
worklists keyed by the operation stay valid as addresses; a cached fact about what the
operation was does not, so a driver still requeues what it changed. A `Use` or `Edge` of
the operation expires. An operation that something names by token is still refused. When
the result count changes, the old results must be unused (a use by the operation's own
old operands aside), new result ids are made, and the explicit edges inside it that
complete it must pass the new count. A replacement may change the number of edges
(`condbr` to `br`). `replace!(ir, op => values)` is the other edit passes write all the
time: forward each result to a replacement (exactly one per result, none of them erased
with the producer) and erase the producer, in one call whose eager checks either pass for
both steps or leave the IR as it was (a `DEBUG` verification that fails afterwards leaves
the edited IR, as for every primitive).

There are no global listeners on the `IR`. A rewrite driver that needs to know what
changed (users of a replaced value, operands of an erased operation, inserted operations)
gets it from the driver's own edit wrapper, as MLIR's rewriter does (the wrapper reads an
operation's operands before it erases it).

### 3.7 Types, effects, source locations

The core stores one type per value and does not interpret it. The Julia layer stores the
widened Julia type there and keeps the inference lattice element (`Const`,
`PartialStruct`, ...) and `CallInfo` in side tables, so consumers stop calling
`widenconst` and `IRCode` export loses nothing on untouched code.

Types and facts are the editor's responsibility, as in Julia's own passes; the IR makes
the safe thing the default and never refuses an edit over them:

- `settype!` sets the type. The Julia layer keeps a value's lattice element only while it
  is still within the stored type, and otherwise drops it (queries then answer from the
  type). Any type is accepted, including one from another type system (cuTile's `Int32`
  to `Tile{Int32,()}`): there is no narrowing rule, no `retype!`, and no
  `forget_facts!`.
- A new or replacing operation starts with the types and flags its creator gives it
  (flags default to none) and no call info; it inherits nothing from the operation it
  replaces. Changing a call's callee or operands drops its call info.
- A pass that changes what a value computes repairs or drops the facts that depended on
  it (types, lattice elements, effect flags of users) before another pass reads them.
  Nothing is inferred again and nothing is invalidated transitively.
- `IRCode(ir)` exports what is stored. It requires Julia semantics, and there is one
  explicit criterion for that, since a type cannot tell (`Tile{Int32,()}` is a Julia type
  too): a consumer that converts the IR to its own type system says so once, on the `IR`:
  a mark on the Julia layer's data, which stays the layer, so its facts keep being
  maintained and its queries keep answering (the layer is not swapped; the mark carries
  the consumer's verifier rules). From then on the Julia layer's checks (the `scf.for`
  bound agreement) no longer apply and the consumer's do, and `IRCode(ir)` and
  `expand_loops!` refuse the IR.
- Branch conditions are the layer's rule: under Julia's, a `Bool` literal (quoted or not)
  or a value of type `<: Bool` (`julia.check_bool` gives one); under a converted mark,
  the consumer's (cuTile: a 0-d `Bool` tile, a `Bool` literal or argument, a shaped one
  only for `if`).
- `replace!` clears the lattice elements of the result ids it keeps; `settype!` as
  above. The primitives tell the layer what they changed (its `drop_facts!`); a pass that
  changes meaning without replacing (the users of a retyped argument) sets the types and
  flags it can vouch for.
- The one place that compares lattice elements is internal: a lift may replace a block
  argument that has a single input by that input only if the input claims no less
  (`aliasable`). That comparison is private to the Julia layer.

`IR_FLAG_UNUSED` is not a fact but an optimization hint about the IR: it is stripped at
import and never exported (the one flag that does not round-trip on untouched code).
Julia's IR verifier takes a binding as a value operand only by the rule of the running
version; the Julia layer's `verify` reports any other (the operation, the operand, the
repair: `Literal(x)`, or a `julia.value` of the binding where the read should run), and
export does not repair it. A `julia.check_bool` whose branch is gone exports as a branch
of its own. Constant queries are split: `literal(ir, operand)` is a representation query;
`known_constant(ir, operand)` is the Julia layer's answer for literals, bindings that are
constant over the IR's `valid_worlds`, and `Const`-typed values. Callee resolution goes
through the same function, bounded by the IR's worlds. `known_constant` keeps a binding's
answer per IR while `valid_worlds` and the world counter are unchanged; without worlds it
asks the current world. `operand_type(ir, x)` gives the type an operand evaluates to,
`Any` when unknown.

Effects: three public queries, derived from the summary described below:

- `removable(ir, op)`: permission to discard an unused evaluation where it stands, under
  the dialect's semantics (for most kinds: effect-free, does not throw, terminates). For
  a Julia statement it is what Julia's own optimizer would erase: inference's flags say
  effect-free and nothrow (from 1.12 `IR_FLAGS_REMOVABLE` includes termination) and the
  statement does not end in `Union{}`. Julia 1.11's inference records no termination and
  its optimizer erases without it, so there an unused statement that might not terminate
  is removable too (1.11 is supported on its own terms). Removability licenses deletion
  only, never motion, speculation or repetition;
- `speculatable(ir, op)`: may run where it did not run before. Julia's imported flags do
  **not** answer this: they hold where inference saw the operation and can rest on what
  dominated it there (a division after a test for zero). The answer comes from the kind
  and the operand types, never from an imported `nothrow`. For a Julia call the proof is
  the callee's and the operand types': `===`; the integer intrinsics that cannot throw, on
  operands of one primitive type; a shift of a fixed-width integer by a count no wider (a
  wider count gives another result in the runtime than compiled up to Julia 1.13,
  julia#63460); `sext_int`/`zext_int`/`trunc_int` to a constant fixed-width type of the
  right width. Such a call, with no operand evaluated in place, is also removable (unless
  typed `Union{}`), repeatable and touches no memory, so a call a pass creates needs no
  flags; a read of a bits field of an immutable object is speculatable only;
- `interferes(ir, a, b)`: whether two operations may conflict in memory if reordered, by
  their memory classes. `false` says nothing about visibility of operands or about
  speculation, which are asked separately.

Unknown kinds answer conservatively. A kind supplies its answers at registration, as one
summary per kind (removable, speculatable, repeatable, memory class; a value or
`(ir, op) -> summary`), and a consumer whose operations need their own answers registers
them as kinds (cuTile's intrinsics are `tile` kinds), not as per-callee hooks and not as
methods on `typeof(f)`.

One description, used by everyone. The summary is the only way a kind describes effects:
a kind has no separate `effects` option, and the per-operation `flags` column is what the
Julia layer imported and exports, an input to its summary and not a second channel. The
effective summary of one operation is public, and it is what DCE, CSE, LICM and a
consumer's own passes read. It speaks of the operation alone (DCE's liveness roots inside
an owner). For an owner, the queries name what they add: `removable` holds only if
everything nested is removable and nothing inside leaves it, `interferes` joins the
memory classes of the subtree, and an owner is speculatable only conservatively (never if
a region can be left early). One leaf conflict test serves both, so LICM does not walk a
subtree per candidate. Evaluating an operand is part of the effective summary, for the
operation's own operands and those on its edges. A binding whose layer does not prove its
read to be data may change, warn or be undefined: the operation is then not
speculatable, reads memory (`:none` becomes `:read`, `:ordered` becomes `:write`) and,
under a constant summary, is not removable. The layer also says which literal operands it
evaluates in place (its internal `in_place`; in Julia, an unquoted expression runs as code
and a bare binding partition may read a global). The core asks the layer about a binding
through its internal `binding_read`, beside `in_place`; without a layer every binding is a
read. A summary given as a function answers for the whole evaluation (Julia's from
inference's flags). A terminator's summary speaks of what it does besides the transfer: a
plain transfer claims removability, which `removable` never gives a terminator alone but
asks of those inside an owner it erases; forwarded operands are used for nothing else. The
memory classes stay the closed set `:none`, `:read`, `:write`, `:ordered`; reads and
writes over a hierarchy of abstract heaps (B3, Pizlo) are the known next step and wait for
a caller (cuTile's CSE runs before its token threading and only merges `:none`). A `pi` is
never speculatable.

**Constant bindings as data.** A Julia binding operand is data when its read is defined,
silent and yields the same value at every execution for which the IR is valid. Such a
`GlobalRef` stays in the IR (nothing is literalized at import) and adds nothing to the
operation's effects; the generic passes know nothing of bindings. A constant can hold a
mutable object: reading its contents still has the effects of the operation that reads
them.

On Julia 1.12 and later, every partition met across `valid_worlds`, including those on
each import walk, must be free of deprecation flags; every leaf must be a defined constant
that is not backdated; the values the leaves hold must agree by `===`. Worlds the process
has not reached yet (a range open at the top, or a finite one past the world counter)
carry the validity contract of inference: the IR's types, `Const` elements and resolved
callees rest on the same partitions, and Julia invalidates the code instance the IR came
from when one of them changes, as far as its recorded dependencies cover the change. A
consumer reusing transformed IR in a later world must establish that its source code
instance is still valid there and that its dependencies cover the binding assumptions the
transform used, or bound the artifact to worlds where they hold. An editor introducing a
binding dependency takes responsibility for its validity. Export copies the range; an
`effects` query neither narrows it nor installs a dependency. Julia 1.12 and 1.13 compare
only the leaves when they invalidate, so deprecating an importing name leaves its reader's
code instance valid: there a read whose walk follows an import stays a read in worlds not
yet reached (1.14 compares the resolved access, its warning included).

Without `valid_worlds`, a binding stays a read on Julia 1.12 and later, though
`known_constant` answers in the current world. Julia 1.11 records no worlds: there a
binding is data when it is defined, constant and not deprecated in the current world,
checked at each query. That is Julia 1.11's own constant-folding assumption (compiled code
may keep the old value after a redefinition, which is unsupported and invalidates
nothing); the deprecation check is RegionIR's. Once RegionIR sees a `julia.latestworld` in
an IR, it treats every `GlobalRef` there as a read. A frozen binding partition in
optimized Julia IR (1.14 onward) names its read and counts as data on its own when it
holds a defined, non-backdated constant and carries no deprecation flag. A value statement
of a literal or of a binding that is data is speculatable and repeatable, like the
constant it reads. The lifts keep their own rule: a block argument with one input is not
replaced by a binding or a partition, data or not.

Counted-loop promotion uses the same effects. An operation of the next arm runs on the
last iteration only if it is speculatable and its results' lattice elements are types. A
hoisted upper bound must be a flat, speculatable, repeatable operation with memory class
`:none` whose value operands are defined outside the loop. The exit test, the increment
and the `not_int` chain the rewrite drops evaluate no operand in place, callee included,
and neither do the bounds it reads once or the operands of a transfer it drops,
duplicates or evaluates on another path.

What this costs: `effects` takes about 150 ns per Julia call, most of it the proof that a
call is total.

Every operation has a source location (the existing debug-info table plus an index per
operation). Inserting or replacing takes `loc` from an explicit argument, else from the
operation being replaced or the insertion anchor.

### 3.8 Structurization and profiles

One pipeline, one CFG representation:

1. **Import.** `IRCode` becomes an `IR` whose body is a single `cfg` operation: one
   region per basic block, phis as block arguments, phi inputs as edge arguments.
   Importing and exporting untouched code preserves execution, types, flags (but
   `IR_FLAG_UNUSED`, §3.7), source locations, call info and `valid_worlds`; statement
   numbering and unreachable blocks are normalized, and that is documented.
2. **Lift**, one of two algorithms, chosen by the profile the caller asks for:
   - *exit-preserving* (the default): place loops and labelled `block`s by the dominator
     tree and turn each CFG edge into `yield`, `break`, `continue` or `return` (Ramsey,
     "Beyond Relooper", ICFP 2022). A block's straight-line operations are emitted before
     the `block`s opened for its merge children, and a successor with one forward
     predecessor is nested in that predecessor's arm; that is what keeps every definition
     lexically visible. Transfers carry the phi inputs and nothing else.
   - *single-exit* (IRStructurizer's algorithm, ported): the EdgeMux normalization and the
     CFGToSCF walk, operating on the shared CFG form.
3. **Optional passes**: counted-loop and `while` promotion (`promote_loops!`, Julia
   layer, `:single_exit` only and the default there: acts only where the counted-range
   contract is proved: constant endpoints, constant-bound whiles, and, for a positive
   constant step, the emptiness test of Julia's `iterate` with the `if` tree that computes
   the last element (Base's `steprange_last` up to 1.14, or a consumer's overlay of it);
   a runtime step or a header-tested `while k <= n` with an unknown `n` stays a loop;
   innermost first); if/else recovery (`form_ifelse!`, for C-like emitters under
   `:exits`: a guard whose open arm breaks to the enclosing label takes the rest of the
   label's region into its empty arm; deepens nesting, so opt-in). Counted loops for a
   target whose loop is exclusive and compares signed (Tile IR's `for`, which wraps;
   MLIR's `scf.for`, whose overflow is undefined): `exclusive_loops!` (Julia layer) leaves
   every `scf.for` exclusive, with a signed counter and a representable last increment, or
   expands it. A constant upper `u` with `u + s` representable becomes `u + 1`; a unit
   range from a constant `c > typemin` counts `k` from `c - 1` and the body reads `k + 1`;
   a counter of 32 bits or fewer counts in the next signed width and the body reads it
   truncated; the rest (a counter of 64 bits or more with a runtime start or step, an
   unsigned one, a constant range whose last increment does not fit) become a `core.loop`
   with the exit test before the increment. <!-- task L: pending decision --> `upper + 1`
   is not exact (`a:typemax` runs zero times; a last element within a step of `typemax`
   runs on from `typemin`), nor is `upper + step` (a wrapped bound gives a wrong trip
   count; an inclusive loop may be empty). A promoted range loop starts from the range's
   first element when that is a literal or a visible value. Exception lifting is part of
   the lift (§3.9).
4. **Verify** the requested profile.

Profiles are named sets of verifier predicates. A consumer asks for the one its target
can express and gets verified output or a located diagnostic:

| Profile | Guarantee |
|---|---|
| `:cfg` | flat explicit-edge CFG |
| `:exits` | structured, with typed exits to any enclosing operation and `return` anywhere |
| `:single_exit` | structured, restricted to the terminator/target pairs listed below |

Under `:exits` with exception handling, a block is placed under its nearest dominator
whose active handlers are a prefix of its own; a block placed away from its immediate
dominator is a label; a block that installs a handler becomes a `try` whose results are
its innermost label's arguments. A value defined in a protected body and read after its
try leaves through the results of the trys and labels in between (single-source try
carries); code without exception handling gets no added input.

`:single_exit` is IRStructurizer's contract, restated: `yield` to the owner; `continue`
and `break` to the nearest enclosing loop, from its body or through `if` arms, never out
of a `try`; `break` to the nearest enclosing `try` from its body, through `if` arms and
inner handlers, never across a loop; `return` in the function body, an `if` arm or a
handler outside any loop, never in a protected body; `unreachable` there, in a try's body,
and right after an operation that never completes.
`test/profiles.jl` holds it as a table of allowed pairs with a positive and a negative
fixture for each boundary.

Structured profiles have no `cfg` operation: an irreducible component is first made
reducible with the multiplexer. The individual predicates stay callable so a pass can
state a narrower precondition. Promotion is a pass.

Under `:single_exit`, `try` rows: `break` to the nearest try from its protected body
through `if` arms and inner handlers, never across a loop or from its own handler; no
`continue`/`break` to a loop out of a try; `return` in a handler outside loops, never in a
protected body. Exception handling a lift cannot structure (a `pop_exception` the normal
path reaches, or one after other work following a leave) is a located
`LiftError(:exceptions)`; a caller that can take unstructured code asks for
`profile = :cfg`.

Wasm consumers take `:exits`. C consumers take `:exits` with `form_ifelse!`; what remains
are forward gotos for breaks across a merge or out of a loop (about 10% of breaks on a
sweep of Base), which a MISRA consumer covers with a Rule 15.1 deviation or by falling
back to `:single_exit` per function. Tile IR and MLIR consumers take `:single_exit` with
promotion, which is IRStructurizer's output in the new data structure.

### 3.9 Exceptions

A `try` operation owns a protected region and a handler region. A value that crosses the
throw edge lives in a *cell*: `cell` declares it, `cell_set` writes it, `cell_get` reads
it in the handler. That is what `UpsilonNode` and `PhiCNode` mean ("store many, read
once"), and it replaces `TryOp.upsilons`, a list of statement indices that use tracking
cannot see. A cell can be unassigned, and can become unassigned again. Cell operations
have identity and ordering effects, so CSE, DCE and LICM respect them through the
ordinary effect queries. `LeaveOp` becomes `break` to the `try`; lowering runs the leave
actions of every protected region an exit crosses, in order.

Cells cover value transport only. Handler installation, the scope operand (absent versus
explicit `nothing`), `pop_exception`, rethrow and lowered `finally` keep Julia's contract.

`try` owns a body and, unless it only sets a scope, a handler, and has an optional scope
operand the layer interprets (none = inherit, a literal `nothing` = empty scope). A
transfer whose target lies outside a protected body leaves it; lowering runs the leave
actions of every body it leaves, innermost first, after the transfer's operands are
evaluated (`left_trys`). `cell` gives a handle of type `Cell{T}`; `cell_set %c[, %v]` (no
value = unassigned) and `cell_get %c -> T`; a cell is fresh unassigned storage each time
its `cell` runs, and the lift declares one per phic at the start of the function body.
Cell accesses claim no effects. `cell_content(ir, c)` is the type a cell's handle
declares, what an emitter allocates the cell as. A `cell_get` may give a narrower type. A
`cell_set` may store a value whose type is not within it: Julia stores values in a phic's
storage that the handler never reads (one assigned after the protected body's last
operation that may throw, the value a `return` passes through a `finally`), and an
emitter may skip a store that is not of the content type at run time. A `cell_set`
without a value unassigns. `pop_exception` names its handler by token (the `enter` in
`:cfg` form, the `try` in structured form). The handler is an entry successor of the try.
A `leave` is followed by a plain branch; a pop that follows other work after a leave of an
outer try is refused, like a pop the normal path reaches (both profiles).

### 3.10 Relation to UnifiedIR

| Topic | UnifiedIR | Here | Bridge |
|---|---|---|---|
| vocabulary, regions, lexical visibility, owner results not visible inside | yes | same | none needed |
| function and region arguments as ordinary values | region-argument statements | region arguments | direct |
| exits name their target; multi-level; sealed in core | yes | same, plus `block` | `block` maps to a `loop` that never continues |
| unstructured escape hatch | `cfg` island with edge bundles | same | direct |
| exception-crossing values | cells | cells | direct |
| flat kinds, operand words, per-kind tables | yes | same, packing private | direct |
| results | one per statement; tuple + `extract` | native multi-result | results to tuple + extracts; a tuple that escapes is materialized |
| mutation | dense / editable / floating states, renumber at `compact!` | always editable, stable ids | the editable state is the common subset |
| use-def | scan | index on request, then maintained | not visible |
| region-owning dialect ops | sealed to core | allowed through an interface | `for`/`while` lower to `loop` |
| floating layout, syntax trees, closures, `await` | yes | out of scope | not applicable |

Moving this IR into Base is not a goal, but nothing here should rule it out. The editing
model of §3.6 is the one Julia's own passes assume (they set types and flags freely,
re-infer where they mark a statement refined, and run `verify_ir` between passes), so it
is a precondition rather than an obstacle. To keep the door open:

- the core stays free of `Compiler` (tested) and of anything Julia-specific;
- storage stays private (§3.4), so a dense scan-friendly layout or a compaction that
  returns a remap (§3.1) can be added if Base's scan-heavy passes need them;
- hot paths are inferable: no closures or indexes in untyped fields (the owner callbacks
  of §3.5 aside);
- the only process-global mutable state is the append-only kind table, and an `IR`'s
  meaning does not depend on registrations made after it was built;
- lattice comparisons take the lattice of the interpreter that produced the IR, not a
  fixed one, wherever they remain (`aliasable`);
- `:cfg` form stays a first-class citizen with its own edit primitives (`redirect!`,
  block arguments), since Julia's optimizer works on a CFG today.
