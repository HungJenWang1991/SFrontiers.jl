# The accuracy step after MCI and MSLE fits: by default (`integration_check = :when_flagged`) the integration check
# runs only when a detector flags the fit, with `true` after every fit, and not with `false`; the detectors (the shape
# ranges and the corner of the truncated normal and the lognormal, under every MCI transformation rule, and the
# effective sample size of
# the JLMS/BC weights of MCI and MSLE fits); the verdict stored in `result.accuracy`; and the messages, each of which
# states the check's verdict and says what the user can try (a note when the check reads OK, and none for the
# effective sample size then), or the
# warning on the check alone. Held fits stay at their start values
# (no warmstart, no Newton iteration), so the data only define the model; their intercept is moved by the location
# of u, so that the residuals stay near the data. No number of a fit depends on the check.

using Test
using SFrontiers
using Random
using Optim: Newton

isdefined(@__MODULE__, :_agree) || include(joinpath(@__DIR__, "close_enough.jl"))

@testset "the accuracy verdict, its detectors and their messages" begin
    SFA = SFrontiers.SFAccuracy
    MB = SFrontiers.MCI_Backend
    DEF = SFA.SF_INTEGRATION_DEFAULTS

    # The value of f() and the text it printed.
    function _acd_capture(f)
        path, io = mktemp()
        r = redirect_stdout(f, io)
        close(io)
        out = read(path, String)
        rm(path; force = true)
        return r, out
    end
    _acd_set!(θ, i, v) = (θ[i isa Integer ? (i:i) : i] .= v; θ)
    _acd_hold = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,))
    _acd_newton = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 100, g_abstol = 1e-6))
    _acd_held(sp, m, θ; kw...) = _acd_capture(() -> sfmodel_fit(; spec = sp, method = m, init = θ,
        optim_options = _acd_hold, jlms_bc_index = false, marginal = false, show_table = false, verbose = false,
        kw...))
    _acd_est(sp, m; kw...) = _acd_capture(() -> sfmodel_fit(; spec = sp, method = m, optim_options = _acd_newton,
        marginal = false, show_table = false, verbose = false, kw...))
    # the messages a fit printed: the lines that begin with "Warning (" or "Note ("
    _acd_msgs(out) = [String(l) for l in split(out, '\n') if startswith(l, "Warning (") || startswith(l, "Note (")]

    # the sentences of the corner messages (a fit at its default rule, or under `rule`)
    corner_mech(rule) = "In this range the inefficiency term is nearly a constant, and the " *
        (rule === :logistic_1_rule ? "default transformation rule (:logistic_1_rule)" : "transformation rule :$rule") *
        " may place too few draws where it lies, so the simulated log-likelihood, jlms and bc may not be accurate even " *
        "when the fit reports convergence. Raising n_draws helps less here than changing the method."
    mech = corner_mech(:logistic_1_rule)
    off = "This warning may be turned off with sfmodel_fit(..., shape_warning = false); the result still records " *
          "the near-degeneracy check in result.accuracy."
    tn_remedy = "refit with method = :MSLE, or with method = :MLE where the model has a closed-form likelihood"
    ess_remedy = "increase n_draws, try transformation = :logistic_2_rule, or refit with method = :MSLE or :MLE " *
                 "where the model allows it"
    msle_ess_remedy = "increase n_draws, or refit with method = :MCI, or with method = :MLE where the model allows it"
    # the start of the effective-sample-size warning of method m: k of n observations low, D draws, smallest s
    esshead(m, k, n, D, s) = "Warning ($m): For $k of the $n observations, the simulated likelihood and the JLMS " *
        "and BC indices are effectively computed from fewer than 10 of the $D draws (effective sample size below " *
        "10; smallest $s). "
    # the sentences on the check, each followed by what to try: the check reads CAUTION or FAIL; OK; it did not run
    # (integration_check = false); it is not available or ended in an error
    fails(s) = "The integration check of this fit reads $s, so the estimates, standard errors and efficiency " *
               "indices may not be accurate. To address this, "
    reads_ok(remedy) = "The integration check of this fit reads OK: the log-likelihood barely changes with four times " *
                       "as many draws. If you want to check further, " * remedy * ", and compare the results."
    notrun = "The integration check was not run for this fit (integration_check = false), so its accuracy has not " *
             "been checked. To check it, refit with integration_check = true; to compare, "
    notavail(reason) = "The integration check was not run for this fit ($reason), so its accuracy has not been " *
                       "checked. To compare, "
    note_off = replace(off, "This warning" => "This note")

    # Cross-sectional data, 200 observations, σᵤ/σᵥ = 2
    rng = MersenneTwister(71)
    N = 200
    X = hcat(ones(N), randn(rng, N))
    y = X * [1.0, 0.5] .+ 0.3 .* randn(rng, N) .- abs.(0.6 .* randn(rng, N))
    b = X \ y
    spTN = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = :TruncatedNormal, type = :prod)
    spLN = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = :Lognormal, type = :prod)
    # θ of a held truncated-normal (lognormal) fit with location μ and scale σᵤ (σ) at S draws
    function _acd_theta(sp, S, μ, σ)
        ix = MB._assemble_MCI_spec(sp.mci_spec, sfmodel_method(method = :MCI, n_draws = S)).idx
        tn = hasproperty(ix.ineff, :sigma_u)
        θ = zeros(ix.noise.ln_sigma_v_sq[end])
        _acd_set!(θ, ix.beta, b .+ [tn ? μ : exp(μ), 0.0])
        _acd_set!(θ, ix.ineff.mu, μ)
        _acd_set!(θ, tn ? ix.ineff.sigma_u : ix.ineff.sigma_sq, 2 * log(σ))
        _acd_set!(θ, ix.noise.ln_sigma_v_sq, log(0.09))
        return θ
    end

    # The truncated-normal scaling-property example at the corner: the model held at θ_bad of test_mci_ess_note.jl
    # (μ = 23.744, σᵤ = 2.2446e-5, so μ/σᵤ is about 1e6), with 200 observations and 512 draws
    rngs = MersenneTwister(2032)
    Xs = hcat(ones(N), randn(rngs, N), randn(rngs, N))
    Zs = hcat(abs.(randn(rngs, N)) .+ 0.5, abs.(randn(rngs, N)) .+ 0.5)
    ys = Xs * [1.0, 0.5, -0.3] .+ 0.3 .* randn(rngs, N) .- 0.5 .* abs.(randn(rngs, N))
    usp = sfmodel_spec(depvar = ys, frontier = Xs, zvar = Zs, hetero = :scaling, noise = :Normal,
                       ineff = :TruncatedNormal, type = :prod)
    m512 = sfmodel_method(method = :MCI, n_draws = 512)
    uix = MB._assemble_MCI_spec(usp.mci_spec, m512).idx
    θbad = zeros(uix.noise.ln_sigma_v_sq[end])
    _acd_set!(θbad, uix.beta, [1.0, 0.5, -0.3]); _acd_set!(θbad, uix.delta, [-1.0162, -6.8898])
    _acd_set!(θbad, uix.ineff.mu, 23.744); _acd_set!(θbad, uix.ineff.sigma_u, 2 * log(2.2446e-5))
    _acd_set!(θbad, uix.noise.ln_sigma_v_sq, 2 * log(0.38398))

    @testset "helpers" begin
        tnrow = SFA.sf_corner_entry(:MCI, :TruncatedNormal, :logistic_1_rule)
        lnrow = SFA.sf_corner_entry(:MCI, :Lognormal, :logistic_1_rule)
        @test tnrow.c == 0.8 && tnrow.ratio == "μ/σᵤ" && lnrow.ratio == "exp(μ/2)/σ"
        # a row applies under every rule, with the same threshold, and holds the rule of the fit
        for (fam, ratio) in ((:TruncatedNormal, "μ/σᵤ"), (:Lognormal, "exp(μ/2)/σ")),
            rule in (:expo_rule, :logistic_1_rule, :logistic_2_rule)
            e = SFA.sf_corner_entry(:MCI, fam, rule)
            @test e === (method = :MCI, family = fam, ratio = ratio, rule = rule, c = 0.8)
            v = SFA.sf_corner_check(e, 51.3, 4096)
            @test v.rule === rule && v.threshold == 51.2 && v.in_range
            @test propertynames(v) == (:method, :family, :ratio, :rule, :c, :n_draws, :threshold, :in_range, :n_above,
                                       :n, :share, :max_value)
        end
        # no row for another family or MSLE
        for fam in (:HalfNormal, :Exponential, :Rayleigh, :Erlang2, :Gamma, :Weibull, :Lomax),
            rule in (:expo_rule, :logistic_1_rule, :logistic_2_rule)
            @test SFA.sf_corner_entry(:MCI, fam, rule) === nothing
        end
        @test SFA.sf_corner_entry(:MSLE, :TruncatedNormal, nothing) === nothing
        @test SFA.sf_corner_entry(:MSLE, :Lognormal, nothing) === nothing
        # the threshold c·√S; a ratio that is NaN counts as beyond it
        v = SFA.sf_corner_check(tnrow, [10.0, 60.0, NaN, 3.0], 4096)
        @test v.threshold == 51.2 && v.n_draws == 4096 && v.in_range
        @test v.n_above == 2 && v.n == 4 && v.share == 0.5
        @test !SFA.sf_corner_check(tnrow, 51.2, 4096).in_range && SFA.sf_corner_check(tnrow, 51.21, 4096).in_range
        # the effective sample size: below 10, or not finite, is low; a detector for MCI and MSLE
        @test SFA.SF_ESS_MIN == 10.0 && SFA.SF_MSLE_ESS_DETECTOR === true
        @test SFA.sf_ess_low(9.99) && SFA.sf_ess_low(NaN) && SFA.sf_ess_low(Inf) && !SFA.sf_ess_low(10.0)
        e = SFA.sf_ess_check(:MCI, [12.0, NaN, 5.0, 400.0], 512; detector = true)
        @test e.n_below == 2 && e.n == 4 && e.in_range && e.detector
        @test SFA.sf_ess_detector(:MCI, [12.0, NaN, 5.0, 400.0], 512).fires
        d = SFA.sf_ess_detector(:MSLE, [1.0, 2.0], 512)
        @test d.fires && d.verdict.in_range && d.verdict.detector && d.verdict.method === :MSLE
        @test d.remedy == msle_ess_remedy && d.off == ""
        dn = SFA.sf_ess_detector(:MSLE, [10.0, 400.0], 512)
        @test !dn.fires && !dn.verdict.in_range && dn.verdict.detector
        # the predict and direct-call warning counts a value that is not finite as low as well
        n_low, _ = _acd_capture(() -> MB._warn_low_ess([NaN, 50.0], 512))
        @test n_low == 1
    end

    @testset "the default and the three settings" begin
        # 512 draws: the check of this fit reads OK (at 256 draws its largest implied shift is just above 0.1)
        m = sfmodel_method(method = :MCI, n_draws = 512)
        # the default, :when_flagged: this fit is not flagged, so its check does not run and the table has no line of
        # it; the flagged fit of the scaling-property example at the corner (below) is checked without the keyword
        rd, outd = _acd_capture(() -> sfmodel_fit(; spec = spTN, method = m, optim_options = _acd_newton,
                                                  marginal = false, show_table = true, verbose = false))
        @test !rd.accuracy.flagged skip = VERSION < v"1.11"
        @test rd.integration_check === nothing skip = VERSION < v"1.11"
        @test rd.accuracy.status === :unverified skip = VERSION < v"1.11"
        @test rd.accuracy.reason == "integration_check = :when_flagged and the fit was not flagged" skip = VERSION < v"1.11"
        @test !occursin("Integration check", outd) && isempty(_acd_msgs(outd)) skip = VERSION < v"1.11"
        r1, _ = _acd_est(spTN, m; integration_check = true)        # the check after every fit
        r0, _ = _acd_est(spTN, m; integration_check = false)
        rw, _ = _acd_est(spTN, m; integration_check = :when_flagged)
        @test _agree(rd.accuracy, rw.accuracy)                     # the default is :when_flagged
        @test r1.integration_check !== nothing && r1.integration_check.n_draws_check == 2048
        @test r1.integration_check.thresholds == DEF
        @test r1.accuracy.status === Symbol(lowercase(String(r1.integration_check.status)))
        @test r1.accuracy.status === :ok skip = VERSION < v"1.11"
        @test r1.accuracy.reason == ""
        @test r0.integration_check === nothing
        @test r0.accuracy.status === :unverified && r0.accuracy.reason == "integration_check = false"
        @test !rw.accuracy.flagged skip = VERSION < v"1.11"
        @test rw.integration_check === nothing skip = VERSION < v"1.11"
        @test rw.accuracy.reason == "integration_check = :when_flagged and the fit was not flagged" skip = VERSION < v"1.11"
        # the detectors are evaluated whatever the setting, and the check changes no number of the fit
        @test _agree(r1.accuracy.detectors, r0.accuracy.detectors) && _agree(rw.accuracy.detectors, r0.accuracy.detectors)
        @test r0.accuracy.detectors.degenerate.n == N && r0.accuracy.detectors.ess.n == N
        for f in (:coeff, :loglikelihood, :std_err, :var_cov_mat, :redflag, :jlms, :bc)
            @test _agree(getproperty(r1, f), getproperty(r0, f)) && _agree(getproperty(rw, f), getproperty(r0, f))
            @test _agree(getproperty(rd, f), getproperty(r0, f))
        end
        # the effective sample size also without jlms_bc_index
        rj, _ = _acd_est(spTN, m; integration_check = false, jlms_bc_index = false)
        @test _agree(rj.accuracy.detectors.ess, r0.accuracy.detectors.ess)
        # :when_flagged runs the check when a detector flags the fit (the scaling-property example at the corner),
        # also as the default: the check's verdict, and the corner's message with the check's FAIL
        rf, _ = _acd_held(usp, m512, θbad; integration_check = :when_flagged)
        @test rf.accuracy.flagged && rf.integration_check !== nothing && rf.accuracy.status === :fail
        rfd, outfd = _acd_held(usp, m512, θbad)
        @test rfd.accuracy.flagged && rfd.integration_check !== nothing && rfd.integration_check.status === :FAIL
        @test rfd.accuracy.status === :fail && isequal(rfd.accuracy, rf.accuracy)
        @test _acd_msgs(outfd)[1] == "Warning (MCI): The truncated-normal ratio μ/σᵤ = 1.06e6 exceeds 18.1, which is " *
                                     "0.8·√S at 512 draws. " * mech * " " * fails("FAIL") * tn_remedy * ". " * off
        # a NamedTuple of thresholds runs the check with them
        rt, _ = _acd_est(spTN, m; integration_check = (ll_caution = 0.2,))
        @test rt.integration_check.thresholds.ll_caution == 0.2
        # an unknown symbol is an error before the fit that names the four forms
        @test_throws "must be true, false, :when_flagged, or a NamedTuple" sfmodel_fit(spec = spTN, method = m,
            integration_check = :always, show_table = false, verbose = false)
        # MSLE: the check with true; the effective sample size is a detector, as for MCI
        rs, _ = _acd_est(spTN, sfmodel_method(method = :MSLE, n_draws = 256); integration_check = true)
        @test rs.integration_check !== nothing
        @test rs.accuracy.detectors.shape === nothing && rs.accuracy.detectors.degenerate === nothing
        @test rs.accuracy.detectors.ess.method === :MSLE && rs.accuracy.detectors.ess.detector
        @test rs.accuracy.detectors.ess.n == N
        # MLE: no simulation
        rm1, _ = _acd_est(spTN, sfmodel_method(method = :MLE))
        @test rm1.accuracy == SFA.sf_accuracy_exact() && rm1.accuracy.status === :exact
        # where the check is not available, the reason (`integration_check = true`: this fit is not flagged)
        ru, _ = _acd_est(spTN, sfmodel_method(method = :MCI, draws = rand(MersenneTwister(1), 1, 256));
                         integration_check = true)
        @test ru.accuracy.status === :unverified && startswith(ru.accuracy.reason, "not available: ")
        @test occursin("user-supplied", ru.accuracy.reason)
    end

    @testset "the corner" begin
        # the scaling-property example at the corner: flagged; the ratio is that of u*, the same for every
        # observation whatever h(z); the message is the corner's with the check's FAIL
        r, out = _acd_held(usp, m512, θbad)
        c = r.accuracy.detectors.degenerate
        @test r.accuracy.flagged && c.in_range
        @test c.method === :MCI && c.family === :TruncatedNormal && c.rule === :logistic_1_rule && c.c == 0.8
        @test c.n_draws == 512 && c.threshold == 0.8 * sqrt(512)
        @test c.n == N && c.n_above == N && c.share == 1.0
        @test c.max_value ≈ 23.744 / 2.2446e-5 rtol = 1e-10
        @test r.integration_check.status === :FAIL && r.accuracy.status === :fail
        msgs = _acd_msgs(out)
        @test msgs[1] == "Warning (MCI): The truncated-normal ratio μ/σᵤ = 1.06e6 exceeds 18.1, which is 0.8·√S at " *
                         "512 draws. " * mech * " " * fails("FAIL") * tn_remedy * ". " * off
        # μ/σᵤ = 10 and exp(μ/2)/σ = 10 at 4,096 draws: not flagged; 100: flagged
        S = 4096
        for (sp, ratio, flagged) in ((spTN, 10.0, false), (spLN, 10.0, false), (spLN, 100.0, true))
            μ = sp === spTN ? ratio * 0.5 : 2 * log(ratio * 0.5)
            rr, _ = _acd_held(sp, sfmodel_method(method = :MCI, n_draws = S), _acd_theta(sp, S, μ, 0.5);
                              integration_check = false)
            cc = rr.accuracy.detectors.degenerate
            @test cc.in_range == flagged && cc.threshold == 51.2
            @test cc.max_value ≈ ratio rtol = 1e-10
            @test cc.family === (sp === spTN ? :TruncatedNormal : :Lognormal)
        end
        # a heteroscedastic μ: the count beyond the threshold, the share and the largest ratio
        z = randn(MersenneTwister(3), N)
        sph = sfmodel_spec(depvar = y, frontier = X, zvar = hcat(ones(N), z), hetero = [:mu], noise = :Normal,
                           ineff = :TruncatedNormal, type = :prod)
        ixh = MB._assemble_MCI_spec(sph.mci_spec, sfmodel_method(method = :MCI, n_draws = S)).idx
        θh = zeros(ixh.noise.ln_sigma_v_sq[end])
        _acd_set!(θh, ixh.beta, b .+ [20.0, 0.0]); _acd_set!(θh, ixh.ineff.mu, [20.0, 15.0])
        _acd_set!(θh, ixh.ineff.sigma_u, 2 * log(0.5)); _acd_set!(θh, ixh.noise.ln_sigma_v_sq, log(0.09))
        rh, outh = _acd_held(sph, sfmodel_method(method = :MCI, n_draws = S), θh; integration_check = false)
        ch = rh.accuracy.detectors.degenerate
        ratios = (20.0 .+ 15.0 .* z) ./ 0.5
        k = count(>(51.2), ratios)
        @test 0 < k < N && ch.n_above == k && ch.n == N && ch.share == k / N
        @test ch.max_value ≈ maximum(ratios) rtol = 1e-10
        @test occursin("The truncated-normal ratio μ/σᵤ exceeds 51.2, which is 0.8·√S at 4096 draws, for $k of " *
                       "$N observations ($(round(100 * k / N; digits = 1))%; largest " *
                       "$(round(maximum(ratios); sigdigits = 3))). ", outh)
        # the other rules: the same check; the message names the rule, and the verdict stores it
        for rule in (:logistic_2_rule, :expo_rule)
            r2, out2 = _acd_held(usp, sfmodel_method(method = :MCI, n_draws = 512, transformation = rule), θbad;
                                 integration_check = false)
            c2 = r2.accuracy.detectors.degenerate
            @test c2.rule === rule && c2.in_range && _agree(c2.threshold, c.threshold) && _agree(c2.max_value, c.max_value)
            @test _acd_msgs(out2)[1] == "Warning (MCI): The truncated-normal ratio μ/σᵤ = 1.06e6 exceeds 18.1, which " *
                                        "is 0.8·√S at 512 draws. " * corner_mech(rule) * " " * notrun * tn_remedy *
                                        ". " * off
        end
        # at the defaults, the lognormal at the ratio 41.6 under :logistic_2_rule (1,024 draws, threshold 25.6): the
        # corner flags the fit, the check runs, and the message states its verdict; at the ratio 10, none of these
        for (ratio, flagged) in ((41.6, true), (10.0, false))
            r3, out3 = _acd_held(spLN, sfmodel_method(method = :MCI, n_draws = 1024, transformation = :logistic_2_rule),
                                 _acd_theta(spLN, 1024, 2 * log(ratio * 0.2), 0.2))
            @test r3.accuracy.detectors.degenerate.in_range == flagged
            corner3 = [l for l in _acd_msgs(out3) if occursin("(MCI): The lognormal ratio", l)]
            @test length(corner3) == flagged
            flagged || continue
            s3 = r3.integration_check.status
            @test s3 in (:OK, :CAUTION, :FAIL)
            @test only(corner3) == (s3 === :OK ? "Note" : "Warning") * " (MCI): The lognormal ratio exp(μ/2)/σ = 41.6 " *
                "exceeds 25.6, which is 0.8·√S at 1024 draws. " * corner_mech(:logistic_2_rule) * " " *
                (s3 === :OK ? reads_ok("refit with method = :MSLE") * " " * note_off :
                              fails(s3) * "refit with method = :MSLE. " * off)
        end
        # panel_TFE by MCI: the ratio of u*, one value; by MSLE: no corner check; no effective-sample-size verdict
        rngp = Xoshiro(41)
        idp = repeat(1:50, inner = 5)
        Xp = randn(rngp, 250, 2)
        zp = randn(rngp, 250)
        yp = repeat(randn(rngp, 50), inner = 5) .+ Xp * [0.6, -0.4] .+ 0.3 .* randn(rngp, 250) .-
             exp.(0.5 .* zp) .* repeat(abs.(randn(rngp, 50)), inner = 5)
        spp = sfmodel_spec(depvar = yp, frontier = Xp, zvar = zp, id = idp, noise = :Normal, ineff = :TruncatedNormal,
                           type = :prod, datatype = :panel_TFE)
        pix = spp.panel_spec.idx
        θp = zeros(pix.ln_sigma_v_sq)
        θp[pix.beta] = [0.6, -0.4]; θp[pix.delta] .= 0.5; θp[pix.mu] = 30.0; θp[pix.ln_sigma_u_sq] = 2 * log(0.5)
        θp[pix.ln_sigma_v_sq] = log(0.09)
        rp, outp = _acd_held(spp, sfmodel_method(method = :MCI, n_draws = 256), θp; integration_check = false)
        cp = rp.accuracy.detectors.degenerate
        @test cp.in_range && cp.n == 1 && cp.threshold == 12.8
        @test cp.max_value ≈ 60.0 rtol = 1e-10
        @test rp.accuracy.detectors.ess === nothing && rp.accuracy.flagged
        @test occursin("Warning (MCI): The truncated-normal ratio μ/σᵤ = 60.0 exceeds 12.8, which is 0.8·√S at 256 " *
                       "draws. ", outp)
        for rule in (:logistic_2_rule, :expo_rule)
            ro, outo = _acd_held(spp, sfmodel_method(method = :MCI, n_draws = 256, transformation = rule), θp;
                                 integration_check = false)
            @test ro.accuracy.detectors.degenerate.rule === rule && _agree(ro.accuracy.detectors.degenerate.max_value, cp.max_value)
            @test only(_acd_msgs(outo)) == "Warning (MCI): The truncated-normal ratio μ/σᵤ = 60.0 exceeds 12.8, which is " *
                "0.8·√S at 256 draws. " * corner_mech(rule) * " " * notrun * tn_remedy * ". " * off
        end
        # panel_TFE lognormal: μ = 2·log(30·0.5), σ = 0.5, so exp(μ/2)/σ = 30, under each rule
        spq = sfmodel_spec(depvar = yp, frontier = Xp, zvar = zp, id = idp, noise = :Normal, ineff = :Lognormal,
                           type = :prod, datatype = :panel_TFE)
        θq = zeros(spq.panel_spec.idx.ln_sigma_v_sq)
        θq[spq.panel_spec.idx.beta] = [0.6, -0.4]; θq[spq.panel_spec.idx.delta] .= 0.5
        θq[spq.panel_spec.idx.mu] = 2 * log(15.0)
        θq[spq.panel_spec.idx.ln_sigma_u_sq] = 2 * log(0.5); θq[spq.panel_spec.idx.ln_sigma_v_sq] = log(0.09)
        for rule in (:logistic_1_rule, :logistic_2_rule, :expo_rule)
            ro, outo = _acd_held(spq, sfmodel_method(method = :MCI, n_draws = 256, transformation = rule), θq;
                                 integration_check = false)
            co = ro.accuracy.detectors.degenerate
            @test co.rule === rule && co.in_range
            @test co.max_value ≈ 30.0 rtol = 1e-10
            @test only(_acd_msgs(outo)) == "Warning (MCI): The lognormal ratio exp(μ/2)/σ = 30.0 exceeds 12.8, which is " *
                "0.8·√S at 256 draws. " * corner_mech(rule) * " " * notrun * "refit with method = :MSLE. " * off
        end
        rq, _ = _acd_held(spp, sfmodel_method(method = :MSLE, n_draws = 256), θp; integration_check = false)
        @test rq.accuracy.detectors.degenerate === nothing && rq.accuracy.detectors.ess === nothing
        @test !rq.accuracy.flagged && rq.accuracy.status === :unverified
    end

    @testset "the verdict" begin
        # :ok and :fail above; :caution: the truncated normal held at μ/σᵤ = 1.3·√S with 1,024 draws; :unverified
        # with integration_check = false
        S = 1024
        r, out = _acd_held(spTN, sfmodel_method(method = :MCI, n_draws = S), _acd_theta(spTN, S, 1.3 * 32 * 0.2, 0.2))
        @test r.accuracy.status === :caution skip = VERSION < v"1.11"
        @test r.accuracy.flagged && r.accuracy.detectors.degenerate.in_range
        @test occursin(" " * fails("CAUTION") * tn_remedy * ". ", out) skip = VERSION < v"1.11"
        # the verdict from its parts
        dets = (nothing, nothing, SFA.sf_ess_detector(:MCI, [50.0, 60.0], 256))
        @test SFA.sf_accuracy_verdict(true, (status = :OK,), dets).status === :ok
        @test SFA.sf_accuracy_verdict(true, (status = :CAUTION,), dets).status === :caution
        @test SFA.sf_accuracy_verdict(true, (status = :FAIL,), dets).status === :fail
        na = SFA.sf_accuracy_verdict(true, (status = :not_available, reason = "user-supplied draws"), dets)
        @test na.status === :unverified && na.reason == "not available: user-supplied draws"
        er = SFA.sf_accuracy_verdict(true, (status = :error, reason = "boom"), dets)
        @test er.status === :unverified && er.reason == "error: boom"
        @test SFA.sf_accuracy_verdict(false, nothing, dets).reason == "integration_check = false"
        @test !SFA.sf_accuracy_verdict(true, (status = :OK,), dets).flagged
        @test propertynames(SFA.sf_accuracy_verdict(true, (status = :OK,), dets)) == (:status, :flagged, :detectors, :reason)
    end

    @testset "the messages" begin
        # the corner, lognormal, with the check's FAIL
        S = 1024
        r, out = _acd_held(spLN, sfmodel_method(method = :MCI, n_draws = S), _acd_theta(spLN, S, 2 * log(41.6 * 0.2), 0.2))
        @test r.accuracy.status === :fail
        @test _acd_msgs(out)[1] == "Warning (MCI): The lognormal ratio exp(μ/2)/σ = 41.6 exceeds 25.6, which is " *
                                    "0.8·√S at 1024 draws. " * mech * " " * fails("FAIL") * "refit with method = " *
                                    ":MSLE. " * off
        # the effective sample size, with the check's FAIL (the scaling-property example at the corner)
        _, out = _acd_held(usp, m512, θbad)
        @test _acd_msgs(out)[2] == "Warning (MCI): For 200 of the 200 observations, the simulated likelihood and the " *
                                   "JLMS and BC indices are effectively computed from fewer than 10 of the 512 draws " *
                                   "(effective sample size below 10; smallest 1.0). " * fails("FAIL") * ess_remedy * "."
        @test length(_acd_msgs(out)) == 2
        # the check was not run (integration_check = false): how to run it, and what to compare with
        _, out = _acd_held(usp, m512, θbad; integration_check = false)
        msgs = _acd_msgs(out)
        @test msgs[1] == "Warning (MCI): The truncated-normal ratio μ/σᵤ = 1.06e6 exceeds 18.1, which is 0.8·√S at " *
                         "512 draws. " * mech * " " * notrun * tn_remedy * ". " * off
        @test endswith(msgs[2], notrun * ess_remedy * ".")
        # the check reads OK: notes, which say what the user can try; the corner's keeps the sentence on turning it off
        r, out = _acd_held(spTN, sfmodel_method(method = :MCI, n_draws = S), _acd_theta(spTN, S, 0.9 * 32 * 0.2, 0.2))
        @test r.accuracy.flagged
        msgs = _acd_msgs(out)
        @test r.accuracy.status === :ok skip = VERSION < v"1.11"
        @test msgs[1] == "Note (MCI): The truncated-normal ratio μ/σᵤ = 28.8 exceeds 25.6, which is 0.8·√S at 1024 " *
                         "draws. " * mech * " " * reads_ok(tn_remedy) * " " * note_off skip = VERSION < v"1.11"
        @test all(startswith("Note (MCI): "), msgs) skip = VERSION < v"1.11"
        # shape_warning = false: only the effective-sample-size message; the verdicts are stored either way
        r0, out0 = _acd_held(usp, m512, θbad; shape_warning = false)
        r1, _ = _acd_held(usp, m512, θbad)
        @test length(_acd_msgs(out0)) == 1 && startswith(_acd_msgs(out0)[1], "Warning (MCI): For 200 of the 200 ")
        @test _agree(r0.accuracy, r1.accuracy)
        # the warning on the check alone: a real fit that no detector flags (MCI, 256 draws: the effective sample
        # size of every observation is above 10; its largest implied shift is just above 0.1 standard errors),
        # checked with integration_check = true
        rs, outs = _acd_est(spTN, sfmodel_method(method = :MCI, n_draws = 256); integration_check = true)
        ic = rs.integration_check
        @test !rs.accuracy.flagged && !rs.accuracy.detectors.ess.in_range skip = VERSION < v"1.11"
        @test ic.status in (:CAUTION, :FAIL) skip = VERSION < v"1.11"
        @test length(_acd_msgs(outs)) == 1 skip = VERSION < v"1.11"
        @test startswith(_acd_msgs(outs)[1], "Warning (MCI): The integration check reads $(ic.status): from 256 to " *
                                             "1024 draws the simulated log-likelihood changes by ") skip = VERSION < v"1.11"
        _, outs0 = _acd_est(spTN, sfmodel_method(method = :MCI, n_draws = 256); integration_check = true,
                            shape_warning = false)
        @test isempty(_acd_msgs(outs0))
        # the warning on the check alone, word for word: FAIL and CAUTION, with and without the shift
        I2 = [1.0 0.0; 0.0 1.0]
        _v(; ll_check, g_diff = [0.0, 0.0], hessian_flag = 0) =
            SFA.sf_integration_verdict(; ll = 0.0, ll_check, n_obs = 200, S = 256, S4 = 1024, V = I2, se = [1.0, 1.0],
                                       hessian_flag, g_diff, theta = [0.5, 1.5], names = ["a", "b"], thresholds = DEF,
                                       seconds = 0.0)
        alone(ic) = SFA.sf_accuracy_messages(:MCI, SFA.sf_accuracy_verdict(true, ic, (nothing, nothing, nothing)), ic,
                                             (nothing, nothing, nothing))
        f = _v(ll_check = -1.5, g_diff = [0.0, -0.75])
        @test only(alone(f)).text == "Warning (MCI): The integration check reads FAIL: from 256 to 1024 draws the " *
            "simulated log-likelihood changes by -1.5 and the largest implied parameter shift is 0.75 standard " *
            "errors (b). The estimates, standard errors and efficiency indices of this fit may therefore not be " *
            "accurate at 256 draws. To address this, refit with more draws; where the model has a closed-form " *
            "likelihood, compare with method = :MLE."
        fn = _v(ll_check = -1.5, hessian_flag = 1)            # not positive definite: no shift
        @test only(alone(fn)).text == "Warning (MCI): The integration check reads FAIL: from 256 to 1024 draws the " *
            "simulated log-likelihood changes by -1.5. The estimates, standard errors and efficiency indices of this " *
            "fit may therefore not be accurate at 256 draws. To address this, refit with more draws; where the " *
            "model has a closed-form likelihood, compare with method = :MLE."
        cn = _v(ll_check = 0.25, hessian_flag = 1)            # not positive definite: no shift
        @test only(alone(cn)).text == "Warning (MCI): The integration check reads CAUTION: from 256 to 1024 draws the " *
            "simulated log-likelihood changes by 0.25. The estimates may be sensitive to the number of draws; refit " *
            "with more draws and compare."
        @test only(alone(cn)).silenceable && !only(alone(cn)).note
        @test isempty(alone(_v(ll_check = 0.01)))
        # the effective sample size has no note: when the check reads OK it prints no message (MCI and MSLE)
        for m in (:MCI, :MSLE)
            d = SFA.sf_ess_detector(m, [5.0, 50.0], 512)
            acc = SFA.sf_accuracy_verdict(true, (status = :OK,), (nothing, nothing, d))
            @test acc.flagged && acc.status === :ok
            @test isempty(SFA.sf_accuracy_messages(m, acc, (status = :OK,), (nothing, nothing, d)))
        end
    end

    @testset "the effective sample size: MSLE, and no message when the check reads OK" begin
        ok = (status = :OK,)
        _msgs(m, setting, ic, dets) = SFA.sf_accuracy_messages(m, SFA.sf_accuracy_verdict(setting, ic, dets), ic, dets)
        # the messages of the effective sample size, word for word, for MCI and MSLE: none when the check reads OK;
        # the warning with the remedy when it reads CAUTION or FAIL; the warning in its "was not run" forms when the
        # check did not run, is not available or ended in an error
        # (an MCI fit under :logistic_1_rule; the remedy under the other rules is tested below)
        for (m, remedy) in ((:MCI, ess_remedy), (:MSLE, msle_ess_remedy))
            d = SFA.sf_ess_detector(m, [5.0, 50.0], 512; rule = m === :MCI ? :logistic_1_rule : nothing)
            dets = (nothing, nothing, d)
            @test d.fires && d.remedy == remedy
            @test isempty(_msgs(m, true, ok, dets))
            for s in (:CAUTION, :FAIL)
                msg = only(_msgs(m, true, (status = s,), dets))
                @test !msg.note && !msg.silenceable
                @test msg.text == esshead(m, 1, 2, 512, "5.0") * fails(String(s)) * remedy * "."
            end
            @test only(_msgs(m, false, nothing, dets)).text ==
                esshead(m, 1, 2, 512, "5.0") * notrun * remedy * "."
            na = (status = :not_available, reason = "user-supplied draws")
            @test only(_msgs(m, true, na, dets)).text ==
                esshead(m, 1, 2, 512, "5.0") * notavail("not available: user-supplied draws") * remedy * "."
            @test only(_msgs(m, true, (status = :error, reason = "boom"), dets)).text ==
                esshead(m, 1, 2, 512, "5.0") * notavail("error: boom") * remedy * "."
            # printed: nothing when the check reads OK, whatever shape_warning; with CAUTION, also with
            # shape_warning = false
            for sw in (true, false)
                _, o = _acd_capture(() -> SFA.sf_print_accuracy(m, SFA.sf_accuracy_verdict(true, ok, dets), ok, dets;
                                                                 shape_warning = sw))
                @test o == ""
                cau = (status = :CAUTION,)
                _, o = _acd_capture(() -> SFA.sf_print_accuracy(m, SFA.sf_accuracy_verdict(true, cau, dets), cau,
                                                                 dets; shape_warning = sw))
                @test _acd_msgs(o) == [esshead(m, 1, 2, 512, "5.0") * fails("CAUTION") * remedy * "."]
            end
        end
        # the corner and the effective sample size flag an MCI fit and the check reads OK: one message, the corner's
        # note; with CAUTION, both warnings, the corner's first
        tnrow = SFA.sf_corner_entry(:MCI, :TruncatedNormal, :logistic_1_rule)
        dc = SFA.sf_corner_detector(tnrow, 28.8, 1024; default_rule = :logistic_1_rule)
        de = SFA.sf_ess_detector(:MCI, [5.0, 50.0], 1024; rule = :logistic_1_rule)
        msg = only(_msgs(:MCI, true, ok, (nothing, dc, de)))
        @test msg.note && msg.silenceable
        @test msg.text == "Note (MCI): The truncated-normal ratio μ/σᵤ = 28.8 exceeds 25.6, which is 0.8·√S at 1024 " *
                          "draws. " * mech * " " * reads_ok(tn_remedy) * " " * note_off
        two = _msgs(:MCI, true, (status = :CAUTION,), (nothing, dc, de))
        @test length(two) == 2 && startswith(two[1].text, "Warning (MCI): The truncated-normal ratio")
        @test two[2].text == esshead(:MCI, 1, 2, 1024, "5.0") * fails("CAUTION") * ess_remedy * "."
        # the corner's message of both families, word for word, under each rule and in every form
        for (fam, name, remedy) in ((:TruncatedNormal, "truncated-normal ratio μ/σᵤ", tn_remedy),
                                    (:Lognormal, "lognormal ratio exp(μ/2)/σ", "refit with method = :MSLE")),
            rule in (:logistic_1_rule, :logistic_2_rule, :expo_rule)
            d = SFA.sf_corner_detector(SFA.sf_corner_entry(:MCI, fam, rule), 28.8, 1024;
                                       default_rule = MB.default_transformation_rule(fam))
            dets = (nothing, d, nothing)
            h = "The " * name * " = 28.8 exceeds 25.6, which is 0.8·√S at 1024 draws. " * corner_mech(rule) * " "
            @test only(_msgs(:MCI, true, ok, dets)).text == "Note (MCI): " * h * reads_ok(remedy) * " " * note_off
            for s in (:CAUTION, :FAIL)
                @test only(_msgs(:MCI, true, (status = s,), dets)).text ==
                    "Warning (MCI): " * h * fails(s) * remedy * ". " * off
            end
            @test only(_msgs(:MCI, false, nothing, dets)).text == "Warning (MCI): " * h * notrun * remedy * ". " * off
            @test only(_msgs(:MCI, true, (status = :not_available, reason = "user-supplied draws"), dets)).text ==
                "Warning (MCI): " * h * notavail("not available: user-supplied draws") * remedy * ". " * off
        end
        # a shape row and the effective sample size, the check OK: the shape's note only, unchanged
        grow = SFA.sf_shape_entry(:MCI, :Gamma, MB.default_transformation_rule(:Gamma))
        msg = only(_msgs(:MCI, true, ok, (SFA.sf_shape_detector(grow, 0.42), nothing, de)))
        @test msg.note && startswith(msg.text, "Note (MCI): The estimated Gamma shape parameter k = 0.42 is below the " *
                                               "threshold of 0.6. ")
        @test endswith(msg.text, " " * reads_ok("refit with transformation = :logistic_2_rule or with more draws " *
                                                "(n_draws)") *
                                 " This note may be turned off with sfmodel_fit(..., shape_warning = false); the " *
                                 "result still records the shape check in result.shape_check.")

        # end to end, at the defaults: an MSLE fit with a low observation (8 draws: every observation is low) is
        # flagged, its integration check runs, the table has the check's line, and it prints the warning with the
        # check's verdict and the MSLE remedy, also with shape_warning = false
        m8 = sfmodel_method(method = :MSLE, n_draws = 8)
        _fit8(; kw...) = _acd_capture(() -> sfmodel_fit(; spec = spTN, method = m8, optim_options = _acd_newton,
                                                        marginal = false, show_table = true, verbose = false, kw...))
        r8, out8 = _fit8()
        e8, ic8 = r8.accuracy.detectors.ess, r8.integration_check
        @test r8.accuracy.flagged && e8.in_range && e8.detector && e8.n_below == N
        @test ic8 !== nothing && ic8.n_draws == 8 && ic8.n_draws_check == 32
        @test r8.accuracy.status === Symbol(lowercase(String(ic8.status))) && r8.accuracy.reason == ""
        @test ic8.status in (:CAUTION, :FAIL) skip = VERSION < v"1.11"
        @test occursin("Integration check: " * SFA.sf_integration_line(ic8), out8)
        msg8 = esshead(:MSLE, N, N, 8, string(round(e8.min_value; sigdigits = 3))) * fails(String(ic8.status)) *
               msle_ess_remedy * "."
        @test _acd_msgs(out8) == [msg8] skip = VERSION < v"1.11"
        r8s, out8s = _fit8(shape_warning = false)
        @test _acd_msgs(out8s) == _acd_msgs(out8) && _agree(r8s.accuracy, r8.accuracy)
        # integration_check = false: the warning in its "was not run" form
        r8f, out8f = _fit8(integration_check = false)
        @test r8f.accuracy.flagged && r8f.integration_check === nothing && r8f.accuracy.status === :unverified
        @test _acd_msgs(out8f) == [esshead(:MSLE, N, N, 8, string(round(e8.min_value; sigdigits = 3))) *
                                   notrun * msle_ess_remedy * "."]
        @test !occursin("Integration check", out8f)
        # the check changes no number of the fit
        for f in (:coeff, :loglikelihood, :std_err, :var_cov_mat, :redflag, :jlms, :bc)
            @test _agree(getproperty(r8f, f), getproperty(r8, f))
        end
        # end to end, at the defaults: an MCI fit flagged by the effective sample size only, whose check reads OK
        # (64 draws): no message, the check's line in the table
        r64, out64 = _acd_capture(() -> sfmodel_fit(; spec = spTN, method = sfmodel_method(method = :MCI, n_draws = 64),
            optim_options = _acd_newton, marginal = false, show_table = true, verbose = false))
        @test r64.accuracy.flagged && r64.accuracy.detectors.ess.in_range skip = VERSION < v"1.11"
        @test r64.accuracy.detectors.degenerate.in_range == false skip = VERSION < v"1.11"
        @test r64.accuracy.status === :ok skip = VERSION < v"1.11"
        @test isempty(_acd_msgs(out64)) skip = VERSION < v"1.11"
        @test occursin("Integration check: OK (", out64) skip = VERSION < v"1.11"
        # an MSLE fit flagged by the effective sample size whose check reads OK (half normal, 1,024 draws): no
        # message, the check's line in the table
        spHN = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = :HalfNormal, type = :prod)
        rh, outh = _acd_capture(() -> sfmodel_fit(; spec = spHN, method = sfmodel_method(method = :MSLE, n_draws = 1024),
            optim_options = _acd_newton, marginal = false, show_table = true, verbose = false))
        @test rh.accuracy.flagged && rh.accuracy.detectors.ess.in_range skip = VERSION < v"1.11"
        @test rh.accuracy.status === :ok skip = VERSION < v"1.11"
        @test isempty(_acd_msgs(outh)) skip = VERSION < v"1.11"
        @test occursin("Integration check: OK (", outh) skip = VERSION < v"1.11"
        # an MSLE fit without a low observation (truncated normal, 2,048 draws): not flagged, no check
        rn, outn = _acd_capture(() -> sfmodel_fit(; spec = spTN, method = sfmodel_method(method = :MSLE, n_draws = 2048),
            optim_options = _acd_newton, marginal = false, show_table = true, verbose = false))
        @test rn.accuracy.detectors.ess.detector && !rn.accuracy.detectors.ess.in_range skip = VERSION < v"1.11"
        @test !rn.accuracy.flagged && rn.integration_check === nothing skip = VERSION < v"1.11"
        @test rn.accuracy.reason == "integration_check = :when_flagged and the fit was not flagged" skip = VERSION < v"1.11"
        @test !occursin("Integration check", outn) && isempty(_acd_msgs(outn)) skip = VERSION < v"1.11"
    end

    @testset "the remedy of the effective sample size and the transformation rule" begin
        _msgs(m, setting, ic, dets) = SFA.sf_accuracy_messages(m, SFA.sf_accuracy_verdict(setting, ic, dets), ic, dets)
        # under :logistic_2_rule, and when the caller does not give the rule, the remedy does not suggest
        # :logistic_2_rule; under the other rules it does
        l2_remedy = "increase n_draws, or refit with method = :MSLE or :MLE where the model allows it"
        for (rule, remedy) in ((:logistic_2_rule, l2_remedy), (nothing, l2_remedy), (:logistic_1_rule, ess_remedy),
                               (:expo_rule, ess_remedy))
            @test SFA.sf_ess_remedy(:MCI, rule) == remedy
            d = SFA.sf_ess_detector(:MCI, [5.0, 50.0], 512; rule = rule)
            @test d.fires && d.remedy == remedy
            dets = (nothing, nothing, d)
            @test only(_msgs(:MCI, true, (status = :FAIL,), dets)).text ==
                esshead(:MCI, 1, 2, 512, "5.0") * fails("FAIL") * remedy * "."
            @test only(_msgs(:MCI, false, nothing, dets)).text ==
                esshead(:MCI, 1, 2, 512, "5.0") * notrun * remedy * "."
            # the warning of predict and of direct calls
            _, o = _acd_capture(() -> MB._warn_low_ess([5.0, 50.0], 512; rule = rule))
            @test endswith(o, "if the check reports CAUTION or FAIL, " * remedy * ".\n")
        end
        _, o = _acd_capture(() -> MB._warn_low_ess([5.0, 50.0], 512))
        @test endswith(o, "if the check reports CAUTION or FAIL, " * l2_remedy * ".\n")
        @test SFA.sf_ess_remedy(:MSLE) == msle_ess_remedy
        @test SFA.sf_ess_detector(:MSLE, [5.0, 50.0], 512).remedy == msle_ess_remedy

        # the Gamma, the Weibull and the Lomax: no message suggests MSLE or MLE, and an MSLE fit is told to try MCI
        # under :logistic_2_rule; every other family, and a caller that gives no family, keep the remedies above
        more, l2_or_more = "increase n_draws", "increase n_draws or try transformation = :logistic_2_rule"
        to_l2 = "increase n_draws, or refit with method = :MCI and transformation = :logistic_2_rule"
        for fam in (:Gamma, :Weibull, :Lomax)
            for (rule, remedy) in ((:logistic_2_rule, more), (nothing, more), (:logistic_1_rule, l2_or_more),
                                   (:expo_rule, l2_or_more))
                @test SFA.sf_ess_remedy(:MCI, rule; family = fam) == remedy
                d = SFA.sf_ess_detector(:MCI, [5.0, 50.0], 512; rule = rule, family = fam)
                @test d.fires && d.remedy == remedy
                @test only(_msgs(:MCI, true, (status = :FAIL,), (nothing, nothing, d))).text ==
                    esshead(:MCI, 1, 2, 512, "5.0") * fails("FAIL") * remedy * "."
                @test only(_msgs(:MCI, false, nothing, (nothing, nothing, d))).text ==
                    esshead(:MCI, 1, 2, 512, "5.0") * notrun * remedy * "."
                _, o = _acd_capture(() -> MB._warn_low_ess([5.0, 50.0], 512; rule = rule, family = fam))
                @test endswith(o, "if the check reports CAUTION or FAIL, " * remedy * ".\n")
            end
            fam === :Gamma && continue
            d = SFA.sf_ess_detector(:MSLE, [5.0, 50.0], 512; family = fam)
            @test d.remedy == to_l2 == SFA.sf_ess_remedy(:MSLE; family = fam)
            @test only(_msgs(:MSLE, true, (status = :CAUTION,), (nothing, nothing, d))).text ==
                esshead(:MSLE, 1, 2, 512, "5.0") * fails("CAUTION") * to_l2 * "."
        end
        for fam in (:HalfNormal, :TruncatedNormal, :Exponential, :Lognormal, :Rayleigh, :Erlang2, nothing)
            @test SFA.sf_ess_remedy(:MCI, :expo_rule; family = fam) == ess_remedy
            @test SFA.sf_ess_remedy(:MCI, :logistic_2_rule; family = fam) == l2_remedy
            @test SFA.sf_ess_remedy(:MSLE; family = fam) == msle_ess_remedy
        end

        # end to end (8 draws, so every observation is low; the check not run): a half-normal fit under
        # :logistic_2_rule names the remedy without :logistic_2_rule; a half-normal fit and an exponential fit at
        # their default rules (:logistic_1_rule, :expo_rule) name it; a Gamma, a Weibull and a Lomax fit name no
        # other method; predict and a direct call of jlms_bc_indices name the remedy of the fit's rule and family
        function _acd_e8(fam, rule)
            sp = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = fam, type = :prod)
            m = rule === nothing ? sfmodel_method(method = :MCI, n_draws = 8) :
                                   sfmodel_method(method = :MCI, n_draws = 8, transformation = rule)
            ispec = MB._assemble_MCI_spec(sp.mci_spec, m)
            θ = zeros(last(ispec.idx.noise.ln_sigma_v_sq))
            θ[ispec.idx.beta] = b
            _acd_set!(θ, ispec.idx.noise.ln_sigma_v_sq, log(0.09))
            fam === :Lomax && _acd_set!(θ, ispec.idx.ineff.alpha, log(2.0))
            r, out = _acd_held(sp, m, θ; integration_check = false)
            _, outp = _acd_capture(() -> predict(r; frontier = X, depvar = y, what = :jlms))
            _, outd = _acd_capture(() -> MB.jlms_bc_indices(ispec, θ))
            return r, ispec, out, outp, outd
        end
        for (fam, rule, remedy) in ((:Lomax, nothing, more), (:HalfNormal, :logistic_2_rule, l2_remedy),
                                    (:HalfNormal, nothing, ess_remedy), (:Exponential, nothing, ess_remedy),
                                    (:Gamma, nothing, l2_or_more), (:Weibull, nothing, l2_or_more),
                                    (:Weibull, :logistic_2_rule, more), (:Lomax, :expo_rule, l2_or_more))
            r, ispec, out, outp, outd = _acd_e8(fam, rule)
            e = r.accuracy.detectors.ess
            @test ispec.transformation === something(rule, MB.default_transformation_rule(fam))
            @test r.accuracy.flagged && e.in_range && e.n_below == N
            # the Lomax at α = 2 is below the threshold of the shape-range check too: its message comes first
            msgs = _acd_msgs(out)
            @test length(msgs) == (fam === :Lomax ? 2 : 1)
            fam === :Lomax && @test startswith(msgs[1], "Warning (MCI): The estimated Lomax shape parameter α = 2.0 ")
            @test msgs[end] == esshead(:MCI, N, N, 8, string(round(e.min_value; sigdigits = 3))) * notrun * remedy * "."
            @test endswith(outp, "if the check reports CAUTION or FAIL, " * remedy * ".\n")
            @test endswith(outd, "if the check reports CAUTION or FAIL, " * remedy * ".\n")
        end
        # the same for MSLE: a Weibull and a Lomax fit are told to try MCI under :logistic_2_rule, a half-normal is not
        for (fam, remedy) in ((:Weibull, to_l2), (:Lomax, to_l2), (:HalfNormal, msle_ess_remedy))
            sp = sfmodel_spec(depvar = y, frontier = X, noise = :Normal, ineff = fam, type = :prod)
            m = sfmodel_method(method = :MSLE, n_draws = 8)
            ix = SFrontiers.MSLE_Backend._assemble_MSLE_spec(sp.msle_spec, m).idx
            θ = zeros(last(ix.noise.ln_sigma_v_sq))
            θ[ix.beta] = b
            _acd_set!(θ, ix.noise.ln_sigma_v_sq, log(0.09))
            r, out = _acd_held(sp, m, θ; integration_check = false)
            e = r.accuracy.detectors.ess
            @test e.in_range && _acd_msgs(out)[end] ==
                esshead(:MSLE, e.n_below, N, 8, string(round(e.min_value; sigdigits = 3))) * notrun * remedy * "."
        end

        # the rule on messages: a computation under :logistic_2_rule, of any family that MCI supports, prints no
        # message that suggests :logistic_2_rule, whether the check reads OK or FAIL, did not run or is not
        # available, for the shape range, the corner, the effective sample size and the check alone
        I2 = [1.0 0.0; 0.0 1.0]
        icf = SFA.sf_integration_verdict(; ll = 0.0, ll_check = -1.5, n_obs = 200, S = 256, S4 = 1024, V = I2,
                                         se = [1.0, 1.0], hessian_flag = 0, g_diff = [0.0, -0.75],
                                         theta = [0.5, 1.5], names = ["a", "b"], thresholds = DEF, seconds = 0.0)
        @test icf.status === :FAIL
        for fam in (:Exponential, :HalfNormal, :TruncatedNormal, :Weibull, :Lognormal, :Lomax, :Rayleigh, :Gamma,
                    :Erlang2, :Erlang3, :Erlang4)
            se = SFA.sf_shape_entry(:MCI, fam, :logistic_2_rule)
            ce = SFA.sf_corner_entry(:MCI, fam, :logistic_2_rule)
            @test (se !== nothing) == (fam in (:Gamma, :Weibull, :Lomax))
            @test (ce !== nothing) == (fam in (:TruncatedNormal, :Lognormal))
            r0 = MB.default_transformation_rule(fam)
            ds = se === nothing ? nothing : SFA.sf_shape_detector(se, 0.3; default_rule = r0)
            dc = ce === nothing ? nothing : SFA.sf_corner_detector(ce, 100.0, 256; default_rule = r0)
            de = SFA.sf_ess_detector(:MCI, [5.0, 50.0], 256; rule = :logistic_2_rule, family = fam)
            na = (status = :not_available, reason = "user-supplied draws")
            for dets in ((ds, dc, de), (nothing, nothing, de), (nothing, nothing, nothing)),
                (setting, ic) in ((true, icf), (true, (status = :OK,)), (false, nothing), (true, na))
                @test !any(msg -> occursin("transformation = :logistic_2_rule", msg.text), _msgs(:MCI, setting, ic, dets))
            end
            @test length(_msgs(:MCI, true, icf, (ds, dc, de))) == (se === nothing && ce === nothing ? 1 : 2)
            @test length(_msgs(:MCI, true, icf, (nothing, nothing, de))) == 1
            _, o = _acd_capture(() -> MB._warn_low_ess([5.0, 50.0], 256; rule = :logistic_2_rule, family = fam))
            @test !isempty(o) && !occursin(":logistic_2_rule", o)
        end
    end

    @testset "the printed change of the log-likelihood" begin
        # four decimals below 100 in absolute value, six significant digits from 100 on; the stored value is not
        # rounded
        fmt = SFA.sf_loglik_change_text
        @test fmt(0.0007) == "0.0007" && fmt(-0.0383) == "-0.0383" && fmt(99.99994) == "99.9999"
        @test fmt(123.45678) == "123.457" && fmt(-3362.1234) == "-3362.12" && fmt(1.6398073779718438e12) == "1.63981e12"
        @test fmt(-9.87654321e30) == "-9.87654e30"                 # rounded in decimal: no binary remainder
        @test fmt(NaN) == "NaN" && fmt(-Inf) == "-Inf"
        # the scaling-property example at the corner: the check's line in the table
        r, out = _acd_capture(() -> sfmodel_fit(; spec = usp, method = m512, init = θbad, optim_options = _acd_hold,
            jlms_bc_index = false, marginal = false, show_table = true, verbose = false))
        Δ = r.integration_check.delta_loglik
        @test occursin("Integration check: " * SFA.sf_integration_line(r.integration_check), out)
        @test occursin("(log-likelihood change from 512 to 2048 draws: " * fmt(Δ) * ";", out)
        @test occursin("draws: 1.63981e12;", out) && !occursin("1.6398073779718438e12", out) skip = VERSION < v"1.11"
        # the warning on the check alone and the line, for a check result with the same change
        I2 = [1.0 0.0; 0.0 1.0]
        ic = SFA.sf_integration_verdict(; ll = 0.0, ll_check = 1.6398073779718438e12, n_obs = 200, S = 512, S4 = 2048,
                                        V = I2, se = [1.0, 1.0], hessian_flag = 1, g_diff = [0.0, 0.0],
                                        theta = [0.5, 1.5], names = ["a", "b"], thresholds = DEF, seconds = 0.0)
        @test _agree(ic.delta_loglik, 1.6398073779718438e12)
        msg = only(SFA.sf_accuracy_messages(:MCI, SFA.sf_accuracy_verdict(true, ic, (nothing, nothing, nothing)), ic,
                                            (nothing, nothing, nothing))).text
        @test startswith(msg, "Warning (MCI): The integration check reads FAIL: from 512 to 2048 draws the simulated " *
                              "log-likelihood changes by 1.63981e12. The estimates, standard errors and efficiency ")
        @test startswith(SFA.sf_integration_line(ic), "FAIL, log-likelihood only (log-likelihood change from 512 to " *
                                                      "2048 draws: 1.63981e12; shift not computed: ")
    end

    @testset "internal refits run no check" begin
        # the bootstrap of the marginal effects (the only refit the package starts itself) refits :MLE models
        zb = randn(MersenneTwister(5), N)
        spb = sfmodel_spec(depvar = y, frontier = X, zvar = hcat(ones(N), zb), hetero = [:mu], noise = :Normal,
                           ineff = :TruncatedNormal, type = :prod)
        rb, _ = _acd_capture(() -> sfmodel_fit(spec = spb, method = sfmodel_method(method = :MLE),
                                               optim_options = _acd_newton, marginal = true, show_table = false,
                                               verbose = false))
        _, outb = _acd_capture(() -> SFrontiers.MLE_Backend.sfmodel_boot_marginal(result = rb, R = 5, seed = 1,
                                                                                  every = 1000))
        @test !occursin("ntegration check", outb)
        @test rb.accuracy.status === :exact
    end
end
