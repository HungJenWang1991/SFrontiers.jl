# lrtest and the sample of its two fits: the error when the numbers of observations differ (and the numbers of firms of
# two panel fits that report them), the fingerprint of the dependent variable that every fit stores and the error
# when two fingerprints differ, the warning for a negative statistic, and the fingerprint under every method, on the
# CPU and (gated) on the GPU. Data, fits and helpers stay inside the outer test set, because runtests.jl includes
# every test file into one module whose constants include `X` and `y`.

using SFrontiers, Test, Random, Optim

isdefined(@__MODULE__, :_agree) || include(joinpath(@__DIR__, "close_enough.jl"))

@testset "lrtest and the sample of its two fits" begin
    NUM = SFrontiers.SFNumerics
    rng = Xoshiro(20261205)
    n = 300
    Xd = hcat(ones(n), randn(rng, n), randn(rng, n))
    yd = Xd * [1.0, 0.5, -0.3] .+ 0.3 .* randn(rng, n) .- abs.(0.6 .* randn(rng, n))
    opt = sfmodel_opt(warmstart_solver = NelderMead(), warmstart_opt = (iterations = 40,),
                      main_solver = Newton(), main_opt = (iterations = 100,))
    _lss_meth(m) = m === :MLE ? sfmodel_method(method = :MLE) : sfmodel_method(method = m, n_draws = 128)
    # thresholds of the integration check far above the simulation error of these fits: every check reads OK, so
    # that the warnings of lrtest on the verdicts (tested in test_lrtest_verdicts_and_copula.jl) stay out of these
    # tests
    _lss_ic = (ll_caution = 1e3, ll_fail = 1e4, shift_caution = 1e3, shift_fail = 1e4)
    _lss_fit(sp, m) = sfmodel_fit(spec = sp, method = _lss_meth(m), optim_options = opt, marginal = false,
                                  integration_check = _lss_ic, show_table = false, verbose = false)
    _lss_err(f) = try
        f(); nothing
    catch e
        e
    end
    _lss_spec(y, X) = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = :HalfNormal, type = :prod)

    spU = _lss_spec(yd, Xd)                 # unrestricted: x1 and x2
    spR = _lss_spec(yd, Xd[:, 1:2])         # restricted: x2 left out
    rU = Dict(m => _lss_fit(spU, m) for m in (:MLE, :MSLE, :MCI))
    rR = Dict(m => _lss_fit(spR, m) for m in (:MLE, :MSLE, :MCI))

    @testset "the fingerprint" begin
        # CRC-32C (Castagnoli) of the standard check string
        @test NUM._sf_crc32c(codeunits("123456789")) == 0xe3069283
        fp = NUM.sf_depvar_fingerprint(yd)
        @test fp isa NamedTuple{(:nobs, :crc32c), Tuple{Int, UInt32}}
        @test fp.nobs == n
        # the checksum of the values' bytes, least significant first (the memory order of a little-endian host)
        ENDIAN_BOM == 0x04030201 && @test fp.crc32c == NUM._sf_crc32c(reinterpret(UInt8, yd))
        # a pinned value, so that a change of the rule shows; Float32 values count as their Float64 copies;
        # -0.0 counts as 0.0; one changed value or a changed order gives another checksum
        @test NUM.sf_depvar_fingerprint([0.0, -0.0, 1.5, -2.25]) == (nobs = 4, crc32c = 0x1cae9101)
        @test NUM.sf_depvar_fingerprint(Float32[1.5, -2.25, 0.0]) == NUM.sf_depvar_fingerprint([1.5, -2.25, 0.0])
        @test NUM.sf_depvar_fingerprint([1.5, -0.0]) == NUM.sf_depvar_fingerprint([1.5, 0.0])
        y2 = copy(yd); y2[17] += 0.25
        @test NUM.sf_depvar_fingerprint(y2) != fp
        @test NUM.sf_depvar_fingerprint(reverse(yd)) != fp
        # every method stores it, from the dependent variable as supplied
        for m in (:MLE, :MSLE, :MCI)
            @test rU[m].depvar_fingerprint == fp
            @test rR[m].depvar_fingerprint == fp
        end
        # Float32 data: the same fingerprint under every method as their Float64 copy
        y32 = Float32.(yd)
        sp32 = _lss_spec(y32, Float32.(Xd))
        fp32 = NUM.sf_depvar_fingerprint(Float64.(y32))
        for m in (:MLE, :MSLE, :MCI)
            @test _lss_fit(sp32, m).depvar_fingerprint == fp32
        end
    end

    @testset "fits of the same sample" begin
        # nested fits by one method: no error, and the statistic of the hand computation
        for m in (:MLE, :MSLE, :MCI)
            lr = @test_logs lrtest(rR[m], rU[m])
            @test _agree(lr.LR, -2 * (rR[m].loglikelihood - rU[m].loglikelihood))
            @test lr.dof == 1
            @test lr.pvalue ≈ SFrontiers._chisq_pvalue(lr.LR, 1)
        end
        # by two methods: accepted (the warning is the one about simulation)
        for (a, b) in ((:MLE, :MSLE), (:MLE, :MCI), (:MSLE, :MCI))
            @test (@test_logs (:warn,) match_mode = :any lrtest(rR[a], rU[b])) isa LRTestResult
        end
    end

    @testset "different numbers of observations" begin
        rS = _lss_fit(_lss_spec(yd[1:250], Xd[1:250, 1:2]), :MLE)
        e = _lss_err(() -> lrtest(rS, rU[:MLE]))
        @test e isa ArgumentError
        @test e.msg == "lrtest: the two fits were estimated on different samples: the restricted fit has 250 " *
                       "observations and the unrestricted fit has 300. A likelihood-ratio test requires both " *
                       "models to be estimated on the same observations."
        e = _lss_err(() -> lrtest(rU[:MSLE], rS; dof = 1))
        @test e isa ArgumentError
        @test occursin("the restricted fit has 300 observations and the unrestricted fit has 250", e.msg)
    end

    @testset "the same count, a different dependent variable" begin
        y2 = copy(yd); y2[17] += 0.25
        r2 = _lss_fit(_lss_spec(y2, Xd[:, 1:2]), :MLE)
        e = _lss_err(() -> lrtest(r2, rU[:MLE]))
        @test e isa ArgumentError
        refusal = "lrtest: the two fits have the same number of observations (300) but their dependent variables " *
                  "are not identical, so they do not count as the same sample. The dependent variables are compared " *
                  "value by value, in row order and in the precision supplied: the same observations in another row " *
                  "order, or a Float32 copy of Float64 data, are refused as well. A likelihood-ratio test requires " *
                  "both models to be estimated on the same observations."
        @test e.msg == refusal
        # the same observations in another row order, and a Float32 copy of them
        for r in (_lss_fit(_lss_spec(reverse(yd), Xd[end:-1:1, 1:2]), :MLE),
                  _lss_fit(_lss_spec(Float32.(yd), Float32.(Xd[:, 1:2])), :MLE))
            e = _lss_err(() -> lrtest(r, rU[:MLE]))
            @test e isa ArgumentError && e.msg == refusal
        end
        @test _lss_err(() -> lrtest(r2, rU[:MCI])) isa ArgumentError
        # a result without a fingerprint: only the count is checked
        nt = Base.structdiff(getfield(r2, :nt), NamedTuple{(:depvar_fingerprint,)})
        r2n = SFrontiers.SFResult(nt, getfield(r2, :backend), getfield(r2, :spec))
        @test !hasproperty(r2n, :depvar_fingerprint)
        @test (@test_logs lrtest(r2n, rU[:MLE])) isa LRTestResult
        rS = _lss_fit(_lss_spec(yd[1:250], Xd[1:250, 1:2]), :MLE)
        rSn = SFrontiers.SFResult(Base.structdiff(getfield(rS, :nt), NamedTuple{(:depvar_fingerprint,)}), :MLE)
        @test _lss_err(() -> lrtest(rSn, rU[:MLE])) isa ArgumentError
    end

    @testset "a negative statistic" begin
        ll_U, ll_R = rU[:MLE].loglikelihood, rR[:MLE].loglikelihood
        negative_msg = "lrtest: the LR statistic is negative ($(round(-2 * (ll_U - ll_R); sigdigits = 6))): the " *
                       "restricted fit has the higher log-likelihood. Either the models are not nested, or the " *
                       "unrestricted fit did not reach its maximum."
        lr = @test_logs (:warn, negative_msg) lrtest(rU[:MLE], rR[:MLE]; dof = 1)
        # the numbers are those of the same call without the warning
        @test _agree(lr.LR, -2 * (ll_U - ll_R)) && lr.LR < 0
        @test lr.pvalue ≈ SFrontiers._chisq_pvalue(lr.LR, 1)
        @test _agree(lr.critical_values, SFrontiers._chisq_crits(1))
        @test (lr.ll_restricted, lr.ll_unrestricted) == (ll_U, ll_R)
        # simulated fits: the last clause
        negative_sim_msg = Regex("^lrtest: the LR statistic is negative \\(-[0-9.e-]+\\): .* or, for simulated " *
                                 "fits, the difference is simulation error\\.\$")
        lr = @test_logs (:warn, negative_sim_msg) lrtest(rU[:MSLE], rR[:MSLE]; dof = 1)
        @test _agree(lr.LR, -2 * (rU[:MSLE].loglikelihood - rR[:MSLE].loglikelihood))
        # with another warning of the call: one warning, the parts joined
        joined = r"computed without simulation.*\nlrtest: the LR statistic is negative"s
        lr = @test_logs (:warn, joined) lrtest(rU[:MSLE], rR[:MLE]; dof = 1)
        @test lr.simulated === :restricted
        # below zero by less than rounding (√eps·max(1, |ℓ_R|, |ℓ_U|)): no warning; by more: the warning
        ntU = getfield(rU[:MLE], :nt)
        tol = sqrt(eps(Float64)) * max(1.0, abs(ll_U))
        rA = SFrontiers.SFResult(merge(ntU, (loglikelihood = ll_U + 0.4 * tol,)), :MLE)    # LR = -0.8 tol
        @test (@test_logs lrtest(rA, rU[:MLE]; dof = 1)).LR < 0
        rB = SFrontiers.SFResult(merge(ntU, (loglikelihood = ll_U + tol,)), :MLE)          # LR = -2 tol
        @test_logs (:warn, r"LR statistic is negative") lrtest(rB, rU[:MLE]; dof = 1)
        @test (@test_logs lrtest(rU[:MLE], rU[:MLE]; dof = 1)).LR == 0
    end

    @testset "a log-likelihood that is not finite" begin
        _ll(r, v) = SFrontiers.SFResult(merge(getfield(r, :nt), (loglikelihood = v,)), getfield(r, :backend))
        for (v, txt) in ((NaN, "NaN"), (-Inf, "-Inf"))
            e = _lss_err(() -> lrtest(_ll(rR[:MLE], v), rU[:MLE]))
            @test e isa ArgumentError
            @test e.msg == "lrtest: the log-likelihood of the restricted fit is not finite ($txt), so the test cannot " *
                           "be computed."
            e = _lss_err(() -> lrtest(rR[:MSLE], _ll(rU[:MSLE], v)))
            @test e isa ArgumentError
            @test e.msg == "lrtest: the log-likelihood of the unrestricted fit is not finite ($txt), so the test " *
                           "cannot be computed."
        end
    end

    @testset "panel fits" begin
        nf, Tp = 60, 5
        NT = nf * Tp
        rp_ = Xoshiro(77)
        idp = repeat(1:nf, inner = Tp)
        XP = hcat(randn(rp_, NT), randn(rp_, NT))
        ZP = randn(rp_, NT)
        yp = repeat(0.5 .* randn(rp_, nf), inner = Tp) .+ XP * [0.6, -0.4] .+ 0.3 .* randn(rp_, NT) .-
             exp.(0.3 .* ZP) .* abs.(0.6 .* randn(rp_, NT))
        _lss_psp(id) = sfmodel_spec(datatype = :panel_TFE, depvar = yp, frontier = XP, zvar = ZP, id = id,
                                    noise = :Normal, ineff = :HalfNormal)
        _lss_pmeth(m) = m === :MLE ? sfmodel_method(method = :MLE) : sfmodel_method(method = m, n_draws = 64)
        _lss_pfit(id, m) = sfmodel_fit(spec = _lss_psp(id), method = _lss_pmeth(m), optim_options = opt,
                                       marginal = false, show_table = false, verbose = false)
        rp = Dict(m => _lss_pfit(idp, m) for m in (:MLE, :MSLE, :MCI))
        fpp = NUM.sf_depvar_fingerprint(yp)
        for m in (:MLE, :MSLE, :MCI)
            @test rp[m].depvar_fingerprint == fpp            # the stacked depvar as supplied, not demeaned
        end
        @test rp[:MCI].n_firms == rp[:MSLE].n_firms == nf
        for (a, b) in ((:MLE, :MSLE), (:MLE, :MCI), (:MSLE, :MCI))
            @test (@test_logs (:warn,) match_mode = :any lrtest(rp[a], rp[b]; dof = 1)) isa LRTestResult
        end
        # the same observations grouped into 50 firms of 6 periods: the error names the two numbers of firms
        r50 = _lss_pfit(repeat(1:50, inner = 6), :MCI)
        @test r50.n_observations == NT && r50.depvar_fingerprint == fpp
        e = _lss_err(() -> lrtest(r50, rp[:MCI]; dof = 1))
        @test e isa ArgumentError
        @test e.msg == "lrtest: the two fits were estimated on different samples: the restricted fit has 50 firms " *
                       "and the unrestricted fit has 60. A likelihood-ratio test requires both models to be " *
                       "estimated on the same observations."
        # the analytic panel results carry no number of firms: count and fingerprint only
        @test !hasproperty(rp[:MLE], :n_firms)
        @test (@test_logs (:warn,) match_mode = :any lrtest(rp[:MLE], r50; dof = 1)) isa LRTestResult
    end

    @testset "on the GPU (gated)" begin
        # CUDA must be loaded before SFrontiers, so the GPU fits run in a separate process (as in
        # test_gpu_equivalence.jl, with the same load path). The fingerprints of the GPU fits must equal the one
        # of the dependent variable computed here.
        julia = joinpath(Sys.BINDIR, Base.julia_exename())
        _lp = join([Base.load_path(); "@v#.#"; "@stdlib"], Sys.iswindows() ? ";" : ":")
        probe_code = "try; using CUDA; println(CUDA.functional()); print(pkgversion(CUDA)); catch; print(false); end"
        probe_cmd = addenv(`$julia --startup-file=no -e $probe_code`, "JULIA_LOAD_PATH" => _lp)
        probe = try
            split(read(probe_cmd, String))
        catch
            String[]
        end
        gpu_ok = !isempty(probe) && probe[1] == "true"
        cuda_v = length(probe) > 1 ? tryparse(VersionNumber, probe[2]) : nothing
        if !gpu_ok
            @test_skip "CUDA not available/functional - GPU fingerprint check skipped"
        elseif cuda_v !== nothing && cuda_v >= v"6.5"
            @warn("GPU fingerprint check skipped: CUDA.jl $cuda_v in the default environment is " *
                  "newer than the versions SFrontiers supports (6.4 or earlier)")
            @test_skip "CUDA.jl newer than 6.4 - GPU fingerprint check skipped"
        else
            mktempdir() do tmp
                write(joinpath(tmp, "y.bin"), yd)
                write(joinpath(tmp, "X.bin"), Xd)
                script = joinpath(tmp, "gpu_fingerprint.jl")
                write(script, """
                    using CUDA, SFrontiers, Optim
                    n = $n
                    y = read!(joinpath(ARGS[1], "y.bin"), Vector{Float64}(undef, n))
                    X = read!(joinpath(ARGS[1], "X.bin"), Matrix{Float64}(undef, n, 3))
                    sp = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = :HalfNormal, type = :prod)
                    opt = sfmodel_opt(warmstart_solver = NelderMead(), warmstart_opt = (iterations = 20,),
                                      main_solver = NelderMead(), main_opt = (iterations = 20,))
                    fit(m, gpu) = sfmodel_fit(spec = sp, optim_options = opt,
                                              method = sfmodel_method(method = m, n_draws = 64, GPU = gpu),
                                              marginal = false, jlms_bc_index = false, show_table = false,
                                              verbose = false)
                    rc = fit(:MCI, false)
                    for m in (:MCI, :MSLE)
                        rg = fit(m, true)
                        println("FP ", m, " GPU=", rg.GPU, " ", rg.depvar_fingerprint.nobs, " ",
                                rg.depvar_fingerprint.crc32c)
                        lrtest(rc, rg; dof = 1)
                        println("LRTEST ", m, " accepted")
                    end
                    """)
                cmd = addenv(`$julia --startup-file=no $script $tmp`, "JULIA_LOAD_PATH" => _lp)
                log = IOBuffer()
                ok = success(pipeline(cmd; stdout = log, stderr = log))
                out = String(take!(log))
                @test ok
                fp = NUM.sf_depvar_fingerprint(yd)
                for m in ("MCI", "MSLE")
                    @test occursin("FP $m GPU=true $(fp.nobs) $(fp.crc32c)", out)
                    @test occursin("LRTEST $m accepted", out)
                end
            end
        end
    end
end
