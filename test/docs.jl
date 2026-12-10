# The code of the README and the manual (`docs/*.md`): every fenced block marked `julia`
# runs. A page's blocks run in order in a module of their own, so a block uses what the
# blocks before it on the same page defined. A block that is not code to run is marked
# otherwise (`text` for printed IR).

const ROOTDIR = dirname(@__DIR__)

# The fenced `julia` blocks of the Markdown text `s`, as (line, code) pairs.
function julia_blocks(s::AbstractString)
    blocks = Tuple{Int, String}[]
    lines = split(s, '\n')
    i = 1
    while i <= length(lines)
        m = match(r"^(\s*)```(\S*)\s*$", lines[i])
        if m === nothing
            i += 1
            continue
        end
        indent, lang = length(m.captures[1]), m.captures[2]
        first = i + 1
        i += 1
        while i <= length(lines) && !occursin(r"^\s*```\s*$", lines[i])
            i += 1
        end
        i <= length(lines) || error("an unclosed code block at line $(first - 1)")
        if lang == "julia"
            code = join((chop(l; head = min(indent, length(l) - length(lstrip(l))), tail = 0)
                         for l in lines[first:i-1]), '\n')
            push!(blocks, (first - 1, code))
        end
        i += 1
    end
    return blocks
end

function run_block(mod::Module, code::AbstractString, where::AbstractString)
    # the block's own `@assert`s and errors fail it; `include_string` names `where` in
    # the stack trace
    include_string(mod, code, where)
    return true
end

pages = [joinpath(ROOTDIR, "README.md");
         sort!(filter(endswith(".md"), readdir(joinpath(ROOTDIR, "docs"); join = true)))]

@testset "the manual's code" begin
    @testset "$(relpath(page, ROOTDIR))" for page in pages
        mod = Module(Symbol(basename(page)))
        for (line, code) in julia_blocks(read(page, String))
            where = "$(relpath(page, ROOTDIR)):$line"
            @test run_block(mod, code, where)
        end
    end
end

# The catalog has an entry for every kind of the package's dialects: a heading that names
# it, or the first cell of a table row.
@testset "the catalog covers every kind" begin
    documented = Set{String}()
    for line in eachline(joinpath(ROOTDIR, "docs", "kinds.md"))
        where = startswith(line, "#") ? line :
                startswith(line, "|") ? split(line, '|')[2] : ""
        for m in eachmatch(r"`((?:core|scf|julia)\.[a-z_]+)`", where)
            push!(documented, m.captures[1])
        end
    end
    registered = Set(string(i.dialect, ".", i.name) for i in (@atomic RegionIR.KINDS.slots)
                     if i.dialect in (:core, :scf, :julia))
    @test setdiff(registered, documented) == Set{String}()
    @test setdiff(documented, registered) == Set{String}()
end
