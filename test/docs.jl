# Each page runs in its own module. Execute Julia examples in order so later
# examples can use earlier definitions.
#
# Compare printed IR on Julia 1.13 only. Inference and numbering vary by version.
# Print in the page's module and display its name as Main, as in a fresh REPL.

const ROOTDIR = dirname(@__DIR__)
const PRINTED_ON = v"1.13"

# Keep fence line numbers for diagnostics. An empty code string marks a printed
# IR block whose expected output is stored in printed[line].
function julia_blocks(s::AbstractString, printed = Dict{Int, String}())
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
        code = join((chop(l; head = min(indent, length(l) - length(lstrip(l))), tail = 0)
                     for l in lines[first:i-1]), '\n')
        if lang == "julia"
            push!(blocks, (first - 1, code))
        elseif lang == "text" && startswith(code, "IR ")
            push!(blocks, (first - 1, ""))
            printed[first - 1] = code
        end
        i += 1
    end
    return blocks
end

function run_block(mod::Module, code::AbstractString, where::AbstractString)
    # Include the page and line in the stack trace for a failed example.
    include_string(mod, code, where)
    return true
end

pages = [joinpath(ROOTDIR, "README.md");
         sort!(filter(endswith(".md"), readdir(joinpath(ROOTDIR, "docs"); join = true)))]

@testset "the manual's code" begin
    @testset "$(relpath(page, ROOTDIR))" for page in pages
        mod = Module(Symbol(basename(page)))
        printed = Dict{Int, String}()
        for (line, code) in julia_blocks(replace(read(page, String), "\r\n" => "\n"), printed)
            where = "$(relpath(page, ROOTDIR)):$line"
            if haskey(printed, line)
                VERSION.major == PRINTED_ON.major && VERSION.minor == PRINTED_ON.minor || continue
                ir = Base.invokelatest(getfield, mod, :ir)
                shown = sprint(io -> show(IOContext(io, :module => mod), MIME"text/plain"(), ir))
                shown = replace(shown, r"Main\.var\"[^\"]+\"\." => "Main.")
                @test rstrip(shown) == rstrip(printed[line])
            else
                @test run_block(mod, code, where)
            end
        end
    end
end

# Each kind appears in a heading or the first column of a table.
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

# Each public name appears once in the first column of the API index.
@testset "the index covers every public name" begin
    listed = String[]
    for line in eachline(joinpath(ROOTDIR, "docs", "api.md"))
        m = match(r"^\| `([^`]+)` \|", line)
        m === nothing || push!(listed, m.captures[1])
    end
    public = [string(n) for n in names(RegionIR) if n !== :RegionIR && Base.ispublic(RegionIR, n)]
    @test allunique(listed)
    @test setdiff(public, listed) == String[]
    @test setdiff(listed, public) == String[]
end
