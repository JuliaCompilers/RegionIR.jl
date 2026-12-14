# A loop owner names regions that `continue` can enter, or has a cycle of
# transfers between its regions. Nesting alone cannot tell us which code
# repeats. In the exits profile, the loop region can include code after
# the loop if the header dominates that code.
function isloop(ir::IR, loop::Op)
    isempty(reentry_regions(ir, loop)) || return true
    own = collect(regions(ir, loop))
    next = [Int[k for t in region_successors(ir, loop, r) if isentry(t)
                for k in findall(==(entry_region(t)), own)] for r in own]
    return !isempty(cycles(next, Set(eachindex(own)), Set{Int}()))
end
