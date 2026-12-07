# Profiles (PLAN §3.8): named sets of predicates on top of the structural verifier, so a
# consumer can ask for the form its target can express.
#
#   :cfg     flat explicit-edge CFG: the root is `[cfg; unreachable]`, the `cfg` has no
#            results, its blocks hold no operation that owns regions, and they end in
#            branches between them, `return` or `unreachable`
#   :exits   structured, with typed exits to any enclosing operation and `return`
#            anywhere; a `cfg` (an island of unstructured control flow) only with
#            `islands = :allow`

const PROFILES = (:cfg, :exits)

function check_profile_args(profile, islands)
    profile === nothing || profile in PROFILES ||
        throw(ArgumentError("unknown profile :$profile; expected one of $(join(PROFILES, ", "))"))
    islands in (:forbid, :allow) ||
        throw(ArgumentError("`islands` must be :forbid or :allow, not :$islands"))
end

function verify_profile!(v::Verifier, profile::Symbol, islands::Symbol)
    ir = v.ir
    if profile === :cfg
        os = collect(ops(ir, ROOT))
        if !(length(os) == 2 && ir.op_kind[os[1].id] == K_CFG && ir.op_kind[os[2].id] == K_UNREACHABLE)
            issue!(v, NO_OP, "profile :cfg: the function body is not one `cfg` followed by `unreachable`")
            return
        end
        cfg = os[1]
        isempty(results(ir, cfg)) || issue!(v, cfg, "profile :cfg: the cfg has results")
        for r in regions(ir, cfg), op in ops(ir, r)
            k = ir.op_kind[op.id]
            if ownsregions(k)
                issue!(v, op, "profile :cfg: $k inside a block")
            elseif isterminator(k)
                ki = kindinfo(k)
                flat = k == K_RETURN || k == K_UNREACHABLE ||
                       ki.terminator == EXPLICIT && all(==(EDGE_BLOCK), ki.edges)
                flat || issue!(v, op, "profile :cfg: $k is not a branch between blocks")
            end
        end
    elseif profile === :exits
        islands === :allow && return
        walk(ir) do op
            ir.op_kind[op.id] == K_CFG &&
                issue!(v, op, "profile :exits: an unstructured cfg island, and `islands = :forbid`")
        end
    end
end
