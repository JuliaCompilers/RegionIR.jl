# Loop analysis. In structured IR with exits, being inside a loop's region does not mean
# running repeatedly: code that follows the loop in the source may sit there when the
# loop's header dominates it (docs/design.md §3.5).

# Whether control can come back into a region of `loop` from inside it, judged from its
# region-owner interface: it names regions for `continue`, or its regions' `yield`s lead
# from one of them back to itself through its regions' entries.
function isloop(ir::IR, loop::Op)
    isempty(reentry_regions(ir, loop)) || return true
    own = collect(regions(ir, loop))
    next = [Int[k for t in region_successors(ir, loop, r) if isentry(t)
                for k in findall(==(entry_region(t)), own)] for r in own]
    return !isempty(cycles(next, Set(eachindex(own)), Set{Int}()))
end
