# lrtest and sf_vs_ols with the integration check of simulated fits: the verdict that ends the `simulation` line, the
# warnings when a check reads CAUTION or FAIL or when the accuracy of a simulated fit has not been verified, and the
# warnings of 2.0.1 (one log-likelihood simulated, different draw settings, user-supplied draws) with the verdict in
# place of the advice to run the check; sf_vs_ols's `simulation` line; the printed p-value; and the copula boundary:
# the warning (mixed = false) or the `reference` line (mixed = true) of lrtest when the unrestricted model adds a
# Clayton, Clayton 90° or Gumbel copula, and the note under the copula table. No number differs from 2.0.1: the
# statistics are those of the hand computation. Data, fits and helpers stay inside the outer test set, because
# runtests.jl includes every test file into one module.

using SFrontiers, Test, Random, Optim

isdefined(@__MODULE__, :_agree) || include(joinpath(@__DIR__, "close_enough.jl"))

@testset "lrtest and sf_vs_ols: the integration check, the p-value and the copula boundary" begin
    rng = Xoshiro(20261206)
    n = 300
    Xd = hcat(ones(n), randn(rng, n))
    yd = Xd * [1.0, 0.5] .+ 0.3 .* randn(rng, n) .- abs.(0.6 .* randn(rng, n))     # σᵤ/σᵥ = 2
    opt = sfmodel_opt(warmstart_solver = NelderMead(), warmstart_opt = (iterations = 100,),
                      main_solver = Newton(), main_opt = (iterations = 50,))
    _spec(ineff; kw...) = sfmodel_spec(; depvar = yd, frontier = Xd, noise = :Normal, ineff = ineff, type = :prod, kw...)
    # the fits run the integration check (`integration_check = true`) unless a test passes another setting
    _fit(sp, m; integration_check = true, kw...) = sfmodel_fit(; spec = sp, method = m, optim_options = opt,
        marginal = false, integration_check = integration_check, show_table = false, verbose = false, kw...)
    _shown(lr) = sprint(show, MIME"text/plain"(), lr)
    # the warnings of a call: their number, their joined text and the value of the call
    function _warned(f)
        logs, v = Test.collect_test_logs(f)
        w = [string(l.message) for l in logs if l.level == Base.CoreLogging.Warn]
        return length(w), join(w, "\n"), v
    end
    _Δ(r) = round(r.integration_check.delta_loglik; digits = 4)
    _word(r) = uppercase(String(r.accuracy.status))
    function _captured(f)
        path, io = mktemp()
        v = redirect_stdout(f, io)
        close(io)
        out = read(path, String)
        rm(path; force = true)
        return v, out
    end

    spH, spT = _spec(:HalfNormal), _spec(:TruncatedNormal)
    mS = sfmodel_method(method = :MSLE, n_draws = 2048)
    rH, rT = _fit(spH, mS), _fit(spT, mS)
    rMLE = _fit(spH, sfmodel_method(method = :MLE))

    @testset "both fits simulated with the same draws and checked OK" begin
        @test rH.accuracy.status === :ok && rT.accuracy.status === :ok
        lr = @test_logs lrtest(rH, rT)
        @test _agree(lr.LR, -2 * (rH.loglikelihood - rT.loglikelihood)) && lr.dof == 1
        @test lr.pvalue ≈ SFrontiers._chisq_pvalue(lr.LR, 1)
        @test lr.simulated === :both
        @test lr.simulation_note == "both log-likelihoods are simulated (MSLE, 2048 draws, same draw settings); " *
            "integration check OK for both fits (log-likelihood change from 2048 to 8192 draws: restricted " *
            "$(_Δ(rH)), unrestricted $(_Δ(rT)))"
        @test occursin("\n  simulation     : " * lr.simulation_note * "\n", _shown(lr))
        @test !occursin("\n  reference      : ", _shown(lr))     # no reference line
    end

    @testset "a fit whose check was not run, and one whose check reads FAIL" begin
        rT0 = _fit(spT, mS; integration_check = false)
        k, w, lr = _warned(() -> lrtest(rH, rT0))
        @test k == 1
        @test _agree(lr.LR, -2 * (rH.loglikelihood - rT0.loglikelihood))
        @test endswith(lr.simulation_note, "; integration check: restricted OK ($(_Δ(rH))), unrestricted not run")
        @test w == "lrtest: the accuracy of the simulated log-likelihood of the unrestricted fit has not been " *
            "verified (its integration check was not run). The LR statistic includes the simulation error of that " *
            "fit, whose size is unknown. To verify it, refit with integration_check = true."
        # :when_flagged with no detector firing is "not run" too
        rTw = _fit(spT, mS; integration_check = :when_flagged)
        @test rTw.accuracy.status === :unverified
        k, w, lr = _warned(() -> lrtest(rH, rTw))
        @test k == 1 && endswith(lr.simulation_note, "unrestricted not run")

        # a fit whose check reads FAIL: the truncated-normal scaling-property example at the corner of
        # test_accuracy_detectors.jl, held by MCI with 512 draws at μ = 23.744, σᵤ = 2.2446e-5, where the draws miss
        # the inefficiency term; against the half-normal model of the same data, fitted with the same draws
        rngs = MersenneTwister(2032)
        Ns = 200
        Xs = hcat(ones(Ns), randn(rngs, Ns), randn(rngs, Ns))
        Zs = hcat(abs.(randn(rngs, Ns)) .+ 0.5, abs.(randn(rngs, Ns)) .+ 0.5)
        ys = Xs * [1.0, 0.5, -0.3] .+ 0.3 .* randn(rngs, Ns) .- 0.5 .* abs.(randn(rngs, Ns))
        usp = sfmodel_spec(depvar = ys, frontier = Xs, zvar = Zs, hetero = :scaling, noise = :Normal,
                           ineff = :TruncatedNormal, type = :prod)
        m512 = sfmodel_method(method = :MCI, n_draws = 512)
        ix = SFrontiers.MCI_Backend._assemble_MCI_spec(usp.mci_spec, m512).idx
        _put!(θ, i, v) = (θ[i isa Integer ? (i:i) : i] .= v; θ)
        θbad = zeros(ix.noise.ln_sigma_v_sq[end])
        _put!(θbad, ix.beta, [1.0, 0.5, -0.3]); _put!(θbad, ix.delta, [-1.0162, -6.8898])
        _put!(θbad, ix.ineff.mu, 23.744); _put!(θbad, ix.ineff.sigma_u, 2 * log(2.2446e-5))
        _put!(θbad, ix.noise.ln_sigma_v_sq, 2 * log(0.38398))
        rF, _ = _captured(() -> sfmodel_fit(spec = usp, method = m512, init = θbad,
            optim_options = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,)), jlms_bc_index = false,
            marginal = false, show_table = false, verbose = false))
        @test rF.accuracy.status === :fail
        rR = _fit(sfmodel_spec(depvar = ys, frontier = Xs, noise = :Normal, ineff = :HalfNormal, type = :prod), m512)
        k, w, lr = _warned(() -> lrtest(rR, rF))
        @test k == 1
        @test _agree(lr.LR, -2 * (rR.loglikelihood - rF.loglikelihood))
        # a change of 100 or more prints with six significant digits (1.63981e12 here)
        ΔF = SFrontiers.SFAccuracy.sf_loglik_change_text(rF.integration_check.delta_loglik)
        @test ΔF == "1.63981e12" skip = VERSION < v"1.11"
        fail = "lrtest: the integration check of the unrestricted fit reads FAIL (log-likelihood change from 512 to " *
            "2048 draws: $ΔF). The LR statistic is $(round(lr.LR; sigdigits = 6)), and a simulation error of " *
            "this size can change the outcome of the test. Do not rely on this test until the fit passes the " *
            "check: refit with more draws, or with method = :MLE where the model has a closed-form likelihood."
        @test occursin(fail, w)
        @test occursin("unrestricted FAIL ($ΔF)", lr.simulation_note) && occursin("unrestricted FAIL ($ΔF)", _shown(lr))
        @test !occursin("1.6398073779718438e12", w * lr.simulation_note) skip = VERSION < v"1.11"
        # the restricted fit's verdict, whatever it is, is in the line, and in a warning unless it is OK
        @test occursin("integration check: restricted $(_word(rR)) ($(_Δ(rR)))", lr.simulation_note)
        @test occursin("the integration check of the restricted fit reads", w) == (rR.accuracy.status !== :ok)
    end

    @testset "under the default, two fits that are not flagged" begin
        # without the keyword the check runs only on a flagged fit, and no detector flags these MSLE fits
        rHd = sfmodel_fit(spec = spH, method = mS, optim_options = opt, marginal = false, show_table = false,
                          verbose = false)
        rTd = sfmodel_fit(spec = spT, method = mS, optim_options = opt, marginal = false, show_table = false,
                          verbose = false)
        @test rHd.integration_check === nothing && rTd.integration_check === nothing
        @test !rHd.accuracy.flagged && !rTd.accuracy.flagged
        @test _agree(rHd.loglikelihood, rH.loglikelihood) && _agree(rTd.loglikelihood, rT.loglikelihood)
        k, w, lr = _warned(() -> lrtest(rHd, rTd))
        @test k == 1
        @test _agree(lr.LR, -2 * (rHd.loglikelihood - rTd.loglikelihood))
        @test endswith(lr.simulation_note, "; integration check: restricted not run, unrestricted not run")
        for who in ("restricted", "unrestricted")
            @test occursin("lrtest: the accuracy of the simulated log-likelihood of the $who fit has not been " *
                "verified (its integration check was not run). The LR statistic includes the simulation error of " *
                "that fit, whose size is unknown. To verify it, refit with integration_check = true.", w)
        end
        # sf_vs_ols on such a fit warns, and its line reads "not run"
        k, w, t = _warned(() -> sf_vs_ols(rHd))
        @test k == 1
        @test endswith(t.simulation_note, "; integration check not run")
        @test occursin("\n  simulation     : " * t.simulation_note * "\n", _shown(t))
        @test occursin("sf_vs_ols: the accuracy of the simulated log-likelihood of the unrestricted fit has not " *
            "been verified (its integration check was not run).", w)
    end

    @testset "the warnings of 2.0.1, with the verdict" begin
        # one log-likelihood simulated
        k, w, lr = _warned(() -> lrtest(rMLE, rT))
        @test k == 1 && lr.simulated === :unrestricted
        @test w == "lrtest: the unrestricted log-likelihood is simulated (MSLE, 2048 draws) and the restricted one " *
            "is computed without simulation, so the simulation error of the unrestricted fit enters the LR " *
            "statistic in full. Integration check: unrestricted OK ($(_Δ(rT)))."
        @test lr.simulation_note == "the unrestricted log-likelihood is simulated (MSLE, 2048 draws); the " *
            "restricted one is computed without simulation; integration check: unrestricted OK ($(_Δ(rT)))"
        # different draw settings, both checks OK: the draws of each fit are named
        rT1 = _fit(spT, sfmodel_method(method = :MSLE, n_draws = 1024))
        @test rT1.accuracy.status === :ok
        k, w, lr = _warned(() -> lrtest(rH, rT1))
        @test k == 1
        @test w == "lrtest: the two simulated log-likelihoods were not computed with the same draws (n_draws 2048 " *
            "vs 1024; distinct_Halton_length $(n * 2048) vs $(n * 1024)). Their simulation errors do not cancel in " *
            "the LR statistic. Integration check OK for both fits (log-likelihood change from 2048 to 8192 draws: " *
            "restricted $(_Δ(rH)); from 1024 to 4096 draws: unrestricted $(_Δ(rT1)))."
        # user-supplied draws: the check is not available for either fit
        U = 0.001 .+ 0.998 .* rand(MersenneTwister(7), n, 64)
        mU = sfmodel_method(method = :MSLE, draws = U)
        rHu, rTu = _fit(spH, mU), _fit(spT, mU)
        k, w, lr = _warned(() -> lrtest(rHu, rTu))
        @test k == 1
        @test startswith(w, "lrtest: both log-likelihoods are simulated with user-supplied draws. lrtest cannot " *
            "check that the two fits used the same draws; their simulation errors partly cancel in the LR " *
            "statistic only if they did. Integration check: restricted not available, unrestricted not available.")
        for who in ("restricted", "unrestricted")
            @test occursin("lrtest: the accuracy of the simulated log-likelihood of the $who fit has not been " *
                "verified (its integration check is not available: the fit used user-supplied draws). The LR " *
                "statistic includes the simulation error of that fit, whose size is unknown. The check is not " *
                "available for user-supplied draws; compare with a fit that uses more draws.", w)
        end
        @test endswith(lr.simulation_note, "(not checked); integration check: restricted not available, " *
                                           "unrestricted not available")
    end

    @testset "a result that holds a check but no `accuracy`" begin
        # results of 2.0.x are of this form: the verdict comes from the stored check
        _without(r, ic) = SFrontiers.SFResult(merge(Base.structdiff(getfield(r, :nt), NamedTuple{(:accuracy,)}),
                                                    (integration_check = ic,)), getfield(r, :backend), getfield(r, :spec))
        oH, oT = _without(rH, rH.integration_check), _without(rT, rT.integration_check)
        @test !hasproperty(oH, :accuracy) && !hasproperty(oT, :accuracy)
        # both checks read OK: the line of the two fits with `accuracy`, and no warning
        lr = @test_logs lrtest(oH, oT)
        @test lr.simulation_note == lrtest(rH, rT).simulation_note
        # a stored FAIL: the verdict is in the line, and the warning is that of a check that reads FAIL
        icF = merge(rT.integration_check, (status = :FAIL, delta_loglik = -1.5))
        k, w, lr = _warned(() -> lrtest(oH, _without(rT, icF)))
        @test k == 1
        @test startswith(w, "lrtest: the integration check of the unrestricted fit reads FAIL (log-likelihood change " *
                            "from 2048 to 8192 draws: -1.5). ")
        @test endswith(lr.simulation_note, "; integration check: restricted OK ($(_Δ(rH))), unrestricted FAIL (-1.5)")
        # no check
        k, w, lr = _warned(() -> lrtest(oH, _without(rT, nothing)))
        @test k == 1 && occursin("has not been verified (its integration check was not run)", w)
        @test endswith(lr.simulation_note, "; integration check: restricted OK ($(_Δ(rH))), unrestricted not run")
        # sf_vs_ols reads the same verdicts
        k, w, t = _warned(() -> sf_vs_ols(_without(rH, icF)))
        @test k == 1 && occursin("\nsf_vs_ols: the integration check of the unrestricted fit reads FAIL", w)
        @test endswith(t.simulation_note, "; integration check FAIL (-1.5)")
        k, w, t = _warned(() -> sf_vs_ols(oH))
        @test k == 1 && !occursin("has not been verified", w)
        @test endswith(t.simulation_note, "; integration check OK ($(_Δ(rH)))")
    end

    @testset "a check that ended in an error, and one that is not available" begin
        # hand-made: the fit with the verdict of a check that did not give one
        function _checked(r, status, reason)
            ic = merge(r.integration_check, (status = status, reason = reason))
            acc = SFrontiers.SFAccuracy.sf_accuracy_verdict(true, ic, (nothing, nothing, nothing))
            return SFrontiers.SFResult(merge(getfield(r, :nt), (integration_check = ic, accuracy = acc)),
                                       getfield(r, :backend), getfield(r, :spec))
        end
        head(fn, why) = "$fn: the accuracy of the simulated log-likelihood of the unrestricted fit has not been " *
            "verified ($why). The LR statistic includes the simulation error of that fit, whose size is unknown. "
        # an error: the check was due and failed, so the warning does not advise to switch it on
        why = "its integration check ended in an error: boom"
        last_ = "The check could not be completed; compare with a fit that uses more draws."
        k, w, lr = _warned(() -> lrtest(rH, _checked(rT, :error, "boom")))
        @test k == 1 && w == head("lrtest", why) * last_
        @test endswith(lr.simulation_note, "unrestricted not available")
        k, w, _ = _warned(() -> sf_vs_ols(_checked(rH, :error, "boom")))
        @test k == 1 && endswith(w, "\n" * head("sf_vs_ols", why) * last_)
        # not available for a reason other than user-supplied draws: settings under which the check can run
        reason = "the fit's recycled Halton sequence has fewer than 4 × n_draws points"
        k, w, _ = _warned(() -> lrtest(rH, _checked(rT, :not_available, reason)))
        @test k == 1 && w == head("lrtest", "its integration check is not available: " * reason) *
                             "To verify it, refit with settings under which the check can run."
    end

    @testset "sf_vs_ols: the simulation line and the warnings" begin
        for m in (:MSLE, :MCI)
            r = m === :MSLE ? rH : _fit(spH, sfmodel_method(method = :MCI, n_draws = 2048))
            k, w, t = _warned(() -> sf_vs_ols(r))
            @test k == 1
            # the numbers of 2.0.1
            @test _agree(t.LR, -2 * (r.OLS_loglikelihood - r.loglikelihood)) && t.dof == 1 && t.mixed
            @test t.pvalue ≈ SFrontiers._mixed_chisq_pvalue(t.LR, 1)
            @test t.simulated === :unrestricted
            v = r.accuracy.status === :ok ? "OK ($(_Δ(r)))" : "$(_word(r)) ($(_Δ(r)))"
            @test t.simulation_note == "the unrestricted log-likelihood is simulated ($m, 2048 draws); the " *
                "restricted one (OLS) is computed without simulation; integration check $v"
            @test occursin("\n  simulation     : " * t.simulation_note * "\n", _shown(t))
            @test startswith(w, "sf_vs_ols: the unrestricted log-likelihood is simulated ($m, 2048 draws) and the " *
                "restricted one is computed without simulation, so the simulation error of the unrestricted fit " *
                "enters the LR statistic in full. Integration check: unrestricted $v.")
            @test occursin("sf_vs_ols: the integration check of the unrestricted fit reads", w) ==
                  (r.accuracy.status in (:caution, :fail))
        end
        # MLE: no line, no warning
        t = @test_logs sf_vs_ols(rMLE)
        @test t.simulated === :none && t.simulation_note == "" && !occursin("simulation", _shown(t))
        # a fit whose check was not run
        k, w, t = _warned(() -> sf_vs_ols(_fit(spH, mS; integration_check = false)))
        @test k == 1
        @test endswith(t.simulation_note, "; integration check not run")
        @test occursin("\nsf_vs_ols: the accuracy of the simulated log-likelihood of the unrestricted fit has not " *
            "been verified (its integration check was not run). The LR statistic includes the simulation error of " *
            "that fit, whose size is unknown. To verify it, refit with integration_check = true.", w)
    end

    @testset "the printed p-value" begin
        cv = (p10 = 1.0, p05 = 2.0, p025 = 3.0, p01 = 4.0)
        lr = LRTestResult(23.207785, 1, 7.270374e-7, true, cv, -104.9699, -93.366)
        @test occursin("\n  p-value        : 7.27e-7\n", _shown(lr))
        @test lr.pvalue == 7.270374e-7                      # the field keeps the full value
        @test occursin("\n  p-value        : 0.003889\n", _shown(LRTestResult(19.17, 6, 0.0038894, false, cv, -91.6, -82.0)))
        @test occursin("\n  p-value        : 0.0001\n", _shown(LRTestResult(15.1, 1, 1.0e-4, false, cv, -9.0, -1.5)))
        @test occursin("\n  p-value        : 9.99e-5\n", _shown(LRTestResult(15.2, 1, 9.99e-5, false, cv, -9.0, -1.4)))
        # three significant digits without a binary remainder
        @test occursin("\n  p-value        : 5.26e-37\n", _shown(LRTestResult(163.0, 1, 5.26e-37, false, cv, -90.0, -8.5)))
        # the constructors of versions before 2.0.0 and of 2.0.x
        @test lr.simulated === :none && lr.simulation_note == "" && lr.reference_note == ""
        lr9 = LRTestResult(1.0, 1, 0.5, false, cv, -2.0, -1.5, :both, "a note")
        @test lr9.simulation_note == "a note" && lr9.reference_note == ""
        @test occursin("\n  simulation     : a note\n", _shown(lr9))
    end

    @testset "a copula added under the alternative" begin
        mC = sfmodel_method(method = :MSLE, n_draws = 256)
        rN = _fit(spH, mC; integration_check = false)
        for (fam, name, where_) in ((:Clayton, "Clayton", "ρ → 0"), (:Clayton90, "Clayton 90°", "ρ → 0"),
                                    (:Gumbel, "Gumbel", "ρ = 1"), (:Gaussian, "Gaussian", ""))
            rC, out = _captured(() -> sfmodel_fit(spec = _spec(:HalfNormal; copula = fam), method = mC,
                optim_options = opt, marginal = false, show_table = true, verbose = false, integration_check = false))
            note = "Note: for the $name copula, the dependence is judged by ρ and Kendall's τ (independence: " *
                   "$where_, τ = 0). To test independence, use lrtest against the model without a copula; see the " *
                   "manual, Identification and testing."
            boundary_msg = "lrtest: the unrestricted model adds a $name copula. Independence is a boundary value of the " *
                "copula parameter ($where_), so the usual χ² reference does not apply (Self and Liang 1987). Use " *
                "mixed = true, which accounts for the boundary; the p-value is then approximate."
            reference_line = "  reference      : mixed, because independence is a boundary value of the $name copula's " *
                "parameter; the p-value is approximate\n"
            k0, w0, lr0 = _warned(() -> lrtest(rN, rC))
            k1, w1, lr1 = _warned(() -> lrtest(rN, rC; mixed = true))
            @test k0 == 1 && k1 == 1                    # the warnings on the unverified fits, joined
            @test _agree(lr0.LR, lr1.LR) && _agree(lr0.LR, -2 * (rN.loglikelihood - rC.loglikelihood)) && lr0.dof == 1
            if fam === :Gaussian                        # independence is an interior point: nothing added
                @test !occursin("Note: for the", out)
                @test !occursin("copula. Independence", w0) && lr0.reference_note == "" && lr1.reference_note == ""
            else
                @test occursin(note, out)
                @test occursin(boundary_msg, w0) && lr0.reference_note == "" && !occursin("reference      :", _shown(lr0))
                @test !occursin("boundary", w1) && occursin(reference_line, _shown(lr1))
            end
        end
        # the restricted fit has a copula too: nothing is added
        rC1 = _fit(_spec(:HalfNormal; copula = :Clayton), mC; integration_check = false)
        rC2 = _fit(_spec(:TruncatedNormal; copula = :Clayton), mC; integration_check = false)
        k, w, lr = _warned(() -> lrtest(rC1, rC2))
        @test !occursin("copula. Independence", w) && lr.reference_note == ""
    end
end
