# The message after a fit whose estimated shape lies where MCI, under every transformation rule, or MSLE at the
# default number of draws (the Weibull and the Lomax) may be less accurate, and the verdict stored in
# `result.shape_check`. The
# thresholds are read from SF_SHAPE_RANGES: "in" is 0.6 times a threshold, "out" 3 times. Every fit is held at
# its start values (no warmstart, no Newton iteration), so the data only define the model, and runs without the
# integration check (`integration_check = false`) unless a test says otherwise, so that the message is the
# warning stating that the check was not run. `shape_warning = false` turns the message off; the verdict is
# stored either way. The effective-sample-size warning of MCI, which `shape_warning` does not turn off, is not
# the subject here: the tests look for the shape message itself.

using Test
using SFrontiers
using Random
using Optim: Newton

isdefined(@__MODULE__, :_agree) || include(joinpath(@__DIR__, "close_enough.jl"))

@testset "the shape-range warning" begin
    SFA = SFrontiers.SFAccuracy
    PBK = SFrontiers.Panel_Backend
    MBK = SFrontiers.MCI_Backend
    # the row of a fit at the default rule of its family (MSLE: no rule)
    _srw_rule0(m, f) = m === :MCI ? MBK.default_transformation_rule(f) : nothing
    _srw_row(m, f) = SFA.sf_shape_entry(m, f, _srw_rule0(m, f))
    _srw_rules = (:expo_rule, :logistic_1_rule, :logistic_2_rule)

    # The value of f() and the text it printed.
    function _srw_capture(f)
        old = stdout
        path, io = mktemp()
        local ret
        redirect_stdout(io)
        try
            ret = f()
        finally
            flush(io); redirect_stdout(old); close(io)
        end
        out = read(path, String)
        rm(path; force = true)
        (ret, out)
    end
    _srw_fit(sp, meth, θ; integration_check = false, kw...) = _srw_capture(() -> sfmodel_fit(; spec = sp,
        method = meth, init = θ, optim_options = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,)),
        jlms_bc_index = false, marginal = false, show_table = false, verbose = false,
        integration_check = integration_check, kw...))
    # the start of the shape message of method m, and the sentence of a fit without the check
    _srw_head(m) = "Warning ($m): The estimated"
    _srw_notrun = "The integration check was not run for this fit (integration_check = false)"

    # Cross-sectional data, 200 observations; θ through the assembled spec's idx: the scale parameter 0 on
    # the log scale, the log of the shape `lnshape` (one value, or one coefficient per column of Z).
    rng = MersenneTwister(50)
    Xc = hcat(ones(200), randn(rng, 200))
    yc = Xc * [1.0, 0.5] .+ 0.3 .* randn(rng, 200) .- abs.(randn(rng, 200))
    function _srw_theta(sp, m, fam, lnshape)
        meth = sfmodel_method(method = m, n_draws = 128)
        idx = m === :MCI ? SFrontiers.MCI_Backend._assemble_MCI_spec(sp.mci_spec, meth).idx :
                           SFrontiers.MSLE_Backend._assemble_MSLE_spec(sp.msle_spec, meth).idx
        θ = zeros(idx.noise.ln_sigma_v_sq)            # the noise parameter comes last
        θ[idx.beta] = Xc \ yc
        shape = fam === :Lomax ? idx.ineff.alpha : idx.ineff.k
        θ[shape] .= lnshape
        θ[idx.noise.ln_sigma_v_sq] = log(0.09)
        return θ
    end
    _srw_spec(fam; kw...) = sfmodel_spec(; depvar = yc, frontier = Xc, noise = :Normal, ineff = fam,
                                         type = :prod, kw...)

    @testset "helpers" begin
        @test SFA.sf_values_below(0.3, 0.5) == (n_below = 1, n = 1, share = 1.0, min_value = 0.3)
        @test SFA.sf_values_below(0.7, 0.5) == (n_below = 0, n = 1, share = 0.0, min_value = 0.7)
        @test SFA.sf_values_below([0.2, 0.9, 0.4, 0.6], 0.5) == (n_below = 2, n = 4, share = 0.5, min_value = 0.2)
        @test SFA.sf_shape_entry(:MCI, :HalfNormal, :logistic_1_rule) === nothing
        @test SFA.sf_shape_entry(:MSLE, :Weibull, nothing) ==
              (method = :MSLE, family = :Weibull, parameter = :k, rule = nothing, threshold = 1.0)
        # no other family has a row under MSLE (the Gamma has no MSLE)
        for fam in (:Gamma, :HalfNormal, :TruncatedNormal, :Exponential, :Lognormal, :Rayleigh, :Erlang2)
            @test SFA.sf_shape_entry(:MSLE, fam, nothing) === nothing
        end
        @test SFA.sf_shape_entry(:MSLE, :Lomax, nothing) ==
              (method = :MSLE, family = :Lomax, parameter = :alpha, rule = nothing, threshold = 30.0)
    end

    @testset "the value and the share in the message" begin
        g, l = _srw_row(:MCI, :Gamma), _srw_row(:MSLE, :Lomax)
        _srw_text(e, v) = SFA.sf_shape_detector(e, v).text
        # three significant digits, or as many more as it takes to print the value below the threshold
        @test occursin("parameter k = 0.3 is below the threshold of 0.6. ", _srw_text(g, 0.3))
        @test occursin("parameter k = 0.123 is below the threshold of 0.6. ", _srw_text(g, 0.12345))
        @test occursin("parameter k = 0.5996 is below the threshold of 0.6. ", _srw_text(g, 0.5996))
        @test occursin("parameter α = 29.96 is below the threshold of 30.0. ", _srw_text(l, 29.96))
        @test occursin("parameter k = 0.5996 is below the threshold of 0.6. ", _srw_text(g, fill(0.5996, 200)))
        # the share in percent with one decimal; "<0.1%" and ">99.9%" when some but not all values lie below
        @test occursin("parameter k is below the threshold of 0.6 for 67 of 200 observations " *
                       "(33.5%; smallest 0.5996). ", _srw_text(g, vcat(0.5996, fill(0.5998, 66), fill(0.9, 133))))
        @test occursin("for 1 of 3000 observations (<0.1%; smallest 0.2). ", _srw_text(g, vcat(0.2, fill(0.9, 2999))))
        @test occursin("for 1999 of 2000 observations (>99.9%; smallest 0.2). ",
                       _srw_text(g, vcat(fill(0.2, 1999), 0.9)))
        @test occursin("for 200 of 200 observations (100.0%; smallest 0.2). ",
                       _srw_text(g, vcat(0.2, fill(0.3, 199))))
        # the verdict's numbers are unchanged, and the verdict alone prints nothing
        v, o = _srw_capture(() -> SFA.sf_shape_check(g, vcat(0.2, fill(0.9, 2999))))
        @test v.share == 1 / 3000 && o == ""
    end

    @testset "an MCI row applies under every rule" begin
        # one threshold for each family under the three rules; the row holds the rule of the fit
        for (fam, par, t) in ((:Gamma, :k, 0.6), (:Weibull, :k, 1.0), (:Lomax, :alpha, 3.0)), rule in _srw_rules
            e = SFA.sf_shape_entry(:MCI, fam, rule)
            @test e === (method = :MCI, family = fam, parameter = par, rule = rule, threshold = t)
            v = SFA.sf_shape_check(e, 0.9 * t)
            @test v.rule === rule && v.threshold == t && v.in_range && !SFA.sf_shape_check(e, t).in_range
            @test propertynames(v) == (:method, :family, :parameter, :rule, :threshold, :in_range, :n_below, :n, :share,
                                       :min_value)
        end
        # the families without a shape check have no row under any rule
        for fam in (:Exponential, :HalfNormal, :TruncatedNormal, :Lognormal, :Rayleigh, :Erlang2, :Erlang3, :Erlang4),
            rule in _srw_rules
            @test SFA.sf_shape_entry(:MCI, fam, rule) === nothing
        end
    end

    @testset "the default rule of each family, cross-sectional and panel_TFE" begin
        MB = SFrontiers.MCI_Backend
        fams = ((:Exponential,     MB.Exponential_MCI(),     PBK.Exponential_Panel(),     :expo_rule),
                (:Weibull,         MB.Weibull_MCI(),         PBK.Weibull_Panel(),         :expo_rule),
                (:Gamma,           MB.Gamma_MCI(),           PBK.Gamma_Panel(),           :expo_rule),
                (:Rayleigh,        MB.Rayleigh_MCI(),        PBK.Rayleigh_Panel(),        :expo_rule),
                (:Erlang2,         MB.Erlang_MCI{2}(),       PBK.Erlang_Panel{2}(),       :expo_rule),
                (:Erlang3,         MB.Erlang_MCI{3}(),       PBK.Erlang_Panel{3}(),       :expo_rule),
                (:Erlang4,         MB.Erlang_MCI{4}(),       PBK.Erlang_Panel{4}(),       :expo_rule),
                (:HalfNormal,      MB.HalfNormal_MCI(),      PBK.HalfNormal_Panel(),      :logistic_1_rule),
                (:TruncatedNormal, MB.TruncatedNormal_MCI(), PBK.TruncatedNormal_Panel(), :logistic_1_rule),
                (:Lognormal,       MB.Lognormal_MCI(),       PBK.Lognormal_Panel(),       :logistic_1_rule),
                (:Lomax,           MB.Lomax_MCI(),           PBK.Lomax_Panel(),           :logistic_2_rule))
        # the cross-sectional table (both methods) and the panel_TFE table agree for every family
        for (fam, tm, tp, rule) in fams
            @test MB.default_transformation_rule(fam) === rule
            @test MB.default_transformation_rule(tm) === rule
            @test PBK.default_panel_transformation(tp) === rule
        end
    end

    # The mechanism and what to try, for each family and rule (α = Lomax, k = Gamma and Weibull).
    _srw_mech(fam, rule) = "In this range the " *
        (fam === :Gamma ? "Gamma density spikes near zero" :
         fam === :Weibull ? "Weibull density spikes near zero and has a heavy tail" : "Lomax density has a heavy tail") *
        ", and the " * (rule === _srw_rule0(:MCI, fam) ? "default transformation rule (:$rule)" :
                                                         "transformation rule :$rule") *
        " may place too few draws there, so the simulated log-likelihood, jlms and bc may not be accurate even when " *
        "the fit reports convergence. "
    _srw_try(fam, rule) = rule === :logistic_2_rule ? "refit with more draws (n_draws)" :
        "refit with transformation = :logistic_2_rule or with more draws (n_draws)"
    # MSLE, the Weibull and the Lomax: one mechanism and one remedy
    _srw_smech = "With a tail this heavy, MSLE may need substantially more draws than the default to approximate the " *
                 "exact log-likelihood accurately, even when the fit reports convergence. "
    _srw_stry = "refit with method = :MCI and transformation = :logistic_2_rule, which is generally more accurate for " *
                "this model, or with substantially more draws"
    _srw_off = "This warning may be turned off with sfmodel_fit(..., shape_warning = false); the result still " *
               "records the shape check in result.shape_check."
    # the forms of the sentence on the check
    _srw_ok(w) = "The integration check of this fit reads OK: the log-likelihood barely changes with four times as many " *
                 "draws. If you want to check further, $w, and compare the results. "
    _srw_bad(s, w) = "The integration check of this fit reads $s, so the estimates, standard errors and efficiency " *
                     "indices may not be accurate. To address this, $w. "
    _srw_off_sentence(w) = "The integration check was not run for this fit (integration_check = false), so its " *
        "accuracy has not been checked. To check it, refit with integration_check = true; to compare, $w. "
    _srw_na(reason, w) = "The integration check was not run for this fit ($reason), so its accuracy has not been " *
                         "checked. To compare, $w. "
    _srw_subject(fam) = "The estimated $fam shape parameter $(fam === :Lomax ? "α" : "k") "

    @testset "cross-sectional MCI $fam, $(something(rule, "the default rule"))" for fam in (:Gamma, :Weibull, :Lomax),
                                                                                   rule in (nothing, _srw_rules...)
        t = _srw_row(:MCI, fam).threshold
        sp = _srw_spec(fam)
        rl = something(rule, _srw_rule0(:MCI, fam))
        meth = rule === nothing ? sfmodel_method(method = :MCI, n_draws = 128) :
                                  sfmodel_method(method = :MCI, n_draws = 128, transformation = rule)
        r, out = _srw_fit(sp, meth, _srw_theta(sp, :MCI, fam, log(0.6 * t)))
        msg = only(l for l in split(out, '\n') if startswith(l, _srw_head(:MCI)))
        @test startswith(msg, "Warning (MCI): " * _srw_subject(fam) * "= ")
        @test endswith(msg, "is below the threshold of $t. " * _srw_mech(fam, rl) * _srw_off_sentence(_srw_try(fam, rl)) *
                            _srw_off)
        @test r.shape_check.in_range && r.shape_check.rule === rl && r.accuracy.flagged
        @test r.shape_check == r.accuracy.detectors.shape
        @test r.shape_check.n_below == 200
        @test r.shape_check.threshold == t
        r, out = _srw_fit(sp, meth, _srw_theta(sp, :MCI, fam, log(3 * t)))
        @test !occursin(_srw_head(:MCI), out)
        @test !r.shape_check.in_range && r.shape_check.rule === rl
        @test r.shape_check.n_below == 0
    end

    @testset "the check of a flagged fit under a rule that is not the default" begin
        # at the default integration_check (:when_flagged) the check runs because the shape lies in the range, and the
        # message states its verdict: here the Gamma and the Weibull under :logistic_2_rule, the Lomax under :expo_rule
        for (fam, rule) in ((:Gamma, :logistic_2_rule), (:Weibull, :logistic_2_rule), (:Lomax, :expo_rule))
            t = _srw_row(:MCI, fam).threshold
            sp = _srw_spec(fam)
            meth = sfmodel_method(method = :MCI, n_draws = 128, transformation = rule)
            r, out = _srw_fit(sp, meth, _srw_theta(sp, :MCI, fam, log(0.6 * t)); integration_check = :when_flagged)
            ic = r.integration_check
            @test r.shape_check.in_range && ic !== nothing && ic.n_draws_check == 512
            @test r.accuracy.status === Symbol(lowercase(String(ic.status))) && ic.status in (:OK, :CAUTION, :FAIL)
            w = _srw_try(fam, rule)
            msg = only(l for l in split(out, '\n') if occursin("(MCI): The estimated", l))
            @test startswith(msg, ic.status === :OK ? "Note (MCI): " : "Warning (MCI): ")
            @test occursin(_srw_mech(fam, rule) * (ic.status === :OK ? _srw_ok(w) : _srw_bad(ic.status, w)), msg)
        end
    end

    @testset "heteroscedastic Gamma shape" begin
        t = _srw_row(:MCI, :Gamma).threshold
        z = randn(MersenneTwister(51), 200)
        sp = _srw_spec(:Gamma; zvar = hcat(ones(200), z), hetero = [:k])
        r, out = _srw_fit(sp, sfmodel_method(method = :MCI, n_draws = 128), _srw_theta(sp, :MCI, :Gamma, [log(t), 1.0]))
        @test r.shape_check.n_below == count(z .< 0)
        @test r.shape_check.n == 200
        @test occursin("of 200 observations", out)
    end

    @testset "transformation rules" begin
        t = _srw_row(:MCI, :Gamma).threshold
        sp = _srw_spec(:Gamma)
        θ = _srw_theta(sp, :MCI, :Gamma, log(0.6 * t))
        # another rule: the message names it, and the verdict stores it
        r, out = _srw_fit(sp, sfmodel_method(method = :MCI, n_draws = 128, transformation = :logistic_1_rule), θ)
        @test occursin("and the transformation rule :logistic_1_rule may place", out)
        @test r.shape_check.in_range && r.shape_check.rule === :logistic_1_rule
        # the default rule passed explicitly counts as the default rule
        r, out = _srw_fit(sp, sfmodel_method(method = :MCI, n_draws = 128, transformation = :expo_rule), θ)
        @test occursin("and the default transformation rule (:expo_rule) may place", out)
        @test r.shape_check.in_range && r.shape_check.rule === :expo_rule
    end

    # the message of an MCI Lomax fit as it prints with integration_check = false, at α = 1.8
    _srw_lmsg(rule) = "Warning (MCI): The estimated Lomax shape parameter α = 1.8 is below the threshold of 3.0. " *
                      _srw_mech(:Lomax, rule) * _srw_off_sentence(_srw_try(:Lomax, rule)) * _srw_off
    # The Lomax at its default rule, :logistic_2_rule: the fit is the fit under :logistic_2_rule in every number
    # and every printed line; the shape-range check applies under it as under :logistic_1_rule (α = 1.8).
    @testset "cross-sectional MCI Lomax at its default rule" begin
        sp = _srw_spec(:Lomax)
        θ = _srw_theta(sp, :MCI, :Lomax, log(1.8))
        _srw_lfit(rule) = _srw_capture(() -> sfmodel_fit(; spec = sp,
            method = rule === nothing ? sfmodel_method(method = :MCI, n_draws = 128) :
                                        sfmodel_method(method = :MCI, n_draws = 128, transformation = rule),
            init = θ, optim_options = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,)),
            marginal = false, show_table = false, verbose = false, integration_check = false))
        r0, o0 = _srw_lfit(nothing)
        r2, o2 = _srw_lfit(:logistic_2_rule)
        @test r0.model.transformation === :logistic_2_rule
        @test r0.shape_check.in_range && r0.shape_check.rule === :logistic_2_rule && r0.accuracy.flagged
        @test _srw_lmsg(:logistic_2_rule) in split(o0, '\n')
        for f in (:coeff, :loglikelihood, :std_err, :var_cov_mat, :redflag, :jlms, :bc, :shape_check, :accuracy)
            @test _agree(getproperty(r0, f), getproperty(r2, f))
        end
        @test o0 == o2
        r1, o1 = _srw_lfit(:logistic_1_rule)
        @test r1.model.transformation === :logistic_1_rule
        @test r1.shape_check.in_range && r1.shape_check.rule === :logistic_1_rule && r1.accuracy.flagged
        @test _srw_lmsg(:logistic_1_rule) in split(o1, '\n')
    end

    # Panel data: 50 firms over 4 periods, half-normal inefficiency scaled by exp(0.5 z), for every family
    # (the fits are held at θ, so the family of the data does not matter).
    rngp = Xoshiro(41)
    id = repeat(1:50, inner = 4)
    Xp = randn(rngp, 200, 2)
    zp = randn(rngp, 200)
    ap = repeat(randn(rngp, 50), inner = 4)
    us = abs.(randn(rngp, 50))
    yp = ap .+ Xp * [0.6, -0.4] .+ 0.3 .* randn(rngp, 200) .- exp.(0.5 .* zp) .* repeat(us, inner = 4)
    _srw_pspec(fam) = sfmodel_spec(depvar = yp, frontier = Xp, zvar = zp, id = id, noise = :Normal, ineff = fam,
                                   type = :prod, datatype = :panel_TFE)
    function _srw_ptheta(spp, fam, shape)
        idx = spp.panel_spec.idx
        θ = zeros(idx.ln_sigma_v_sq)                  # the noise parameter comes last
        θ[idx.beta] = [0.6, -0.4]
        θ[idx.delta] .= 0.5
        θ[idx.ln_sigma_v_sq] = log(0.09)
        θ[fam === :Gamma ? idx.ln_theta : idx.ln_lambda] = 0.0
        θ[fam === :Lomax ? idx.ln_alpha : idx.ln_k] = log(shape)
        return θ
    end

    @testset "panel_TFE $m $fam, $(something(rule, "the default rule"))" for (m, fam) in
            ((:MCI, :Gamma), (:MCI, :Weibull), (:MCI, :Lomax)), rule in (nothing, _srw_rules...)
        t = _srw_row(m, fam).threshold
        spp = _srw_pspec(fam)
        rl = something(rule, _srw_rule0(m, fam))
        meth = rule === nothing ? sfmodel_method(method = m, n_draws = 64) :
                                  sfmodel_method(method = m, n_draws = 64, transformation = rule)
        r, out = _srw_fit(spp, meth, _srw_ptheta(spp, fam, 0.6 * t))
        @test hasproperty(r, :shape_check)
        msg = only(l for l in split(out, '\n') if startswith(l, _srw_head(m)))
        @test endswith(msg, " is below the threshold of $t. " * _srw_mech(fam, rl) *
                            _srw_off_sentence(_srw_try(fam, rl)) * _srw_off)
        @test r.shape_check.in_range && r.shape_check.rule === rl
        @test r.shape_check.n == 1
        @test r.shape_check.threshold == t
        @test r.shape_check == r.accuracy.detectors.shape
        r, out = _srw_fit(spp, meth, _srw_ptheta(spp, fam, 3 * t))
        @test !occursin(_srw_head(m), out)
        @test !r.shape_check.in_range && r.shape_check.rule === rl
        @test r.shape_check.n == 1
    end

    # panel_TFE: at the default rule the shape-range check is the only detector (no corner, no effective sample
    # size); at α = 1.8 it flags the fit, so the check runs at the default integration_check, as it does with
    # integration_check = true; every number and printed line is that of the fit under :logistic_2_rule.
    @testset "panel_TFE MCI Lomax at its default rule" begin
        spp = _srw_pspec(:Lomax)
        θp = _srw_ptheta(spp, :Lomax, 1.8)
        _srw_plfit(rule; kw...) = _srw_capture(() -> sfmodel_fit(; spec = spp,
            method = rule === nothing ? sfmodel_method(method = :MCI, n_draws = 64) :
                                        sfmodel_method(method = :MCI, n_draws = 64, transformation = rule),
            init = θp, optim_options = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,)),
            marginal = false, show_table = false, verbose = false, kw...))
        r0, o0 = _srw_plfit(nothing)
        r2, o2 = _srw_plfit(:logistic_2_rule)
        @test r0.shape_check.in_range && r0.shape_check.rule === :logistic_2_rule
        @test isequal(r0.accuracy.detectors, (shape = r0.shape_check, degenerate = nothing, ess = nothing))
        @test r0.accuracy.flagged && r0.integration_check !== nothing
        @test r0.accuracy.status === Symbol(lowercase(String(r0.integration_check.status)))
        @test occursin("(MCI): The estimated Lomax shape parameter α = 1.8 is below the threshold of 3.0. " *
                       _srw_mech(:Lomax, :logistic_2_rule), o0)
        # above the threshold: not flagged, and the check does not run
        rh, oh = _srw_fit(spp, sfmodel_method(method = :MCI, n_draws = 64), _srw_ptheta(spp, :Lomax, 6.0);
                          integration_check = :when_flagged)
        @test !rh.accuracy.flagged && rh.integration_check === nothing && rh.accuracy.status === :unverified
        @test !occursin("The estimated Lomax shape parameter", oh)
        for f in (:coeff, :loglikelihood, :std_err, :var_cov_mat, :redflag, :jlms, :bc, :shape_check, :accuracy)
            @test _agree(getproperty(r0, f), getproperty(r2, f))
        end
        @test o0 == o2
        r0c, o0c = _srw_plfit(nothing; integration_check = true)
        r2c, o2c = _srw_plfit(:logistic_2_rule; integration_check = true)
        @test r0c.integration_check !== nothing && r0c.integration_check.status in (:OK, :CAUTION, :FAIL)
        @test r0c.accuracy.status !== :unverified && r0c.accuracy.flagged && _agree(r0c.accuracy, r0.accuracy)
        @test _agree(r0c.integration_check.loglik_check, r2c.integration_check.loglik_check)
        @test _agree(r0c.accuracy, r2c.accuracy) && _agree(r0c.coeff, r0.coeff) && o0c == o2c
        r1, o1 = _srw_plfit(:logistic_1_rule; integration_check = false)
        @test r1.shape_check.in_range && r1.shape_check.rule === :logistic_1_rule && r1.accuracy.flagged
        @test _srw_lmsg(:logistic_1_rule) in split(o1, '\n')
    end

    # MSLE Weibull fits held at k = 0.6 and 1.4, cross-sectional and panel_TFE
    @testset "MSLE Weibull, $kind" for kind in ("cross-sectional", "panel_TFE")
        panel = kind == "panel_TFE"
        sp = panel ? _srw_pspec(:Weibull) : _srw_spec(:Weibull)
        D = panel ? 64 : 128
        _θ(k) = panel ? _srw_ptheta(sp, :Weibull, k) : _srw_theta(sp, :MSLE, :Weibull, log(k))
        meth = sfmodel_method(method = :MSLE, n_draws = D)
        head = "The estimated Weibull shape parameter k = 0.6 is below the threshold of 1.0. " * _srw_smech
        _shape(out) = [l for l in split(out, '\n') if occursin("(MSLE): The estimated", l)]
        # not run: integration_check = false
        r, out = _srw_fit(sp, meth, _θ(0.6))
        @test only(_shape(out)) == "Warning (MSLE): " * head * _srw_off_sentence(_srw_stry) * _srw_off
        @test r.shape_check.in_range && r.shape_check.rule === nothing && r.shape_check.threshold == 1.0
        @test r.shape_check.method === :MSLE && r.shape_check.n == (panel ? 1 : 200)
        @test r.shape_check == r.accuracy.detectors.shape && r.accuracy.flagged && r.accuracy.detectors.degenerate === nothing
        # flagged, so the check runs at the default setting, and the message states its verdict
        rw, outw = _srw_fit(sp, meth, _θ(0.6); integration_check = :when_flagged)
        ic = rw.integration_check
        @test ic !== nothing && ic.n_draws_check == 4D && ic.status in (:OK, :CAUTION, :FAIL)
        @test only(_shape(outw)) == (ic.status === :OK ?
            "Note (MSLE): " * head * _srw_ok(_srw_stry) * replace(_srw_off, "This warning" => "This note") :
            "Warning (MSLE): " * head * _srw_bad(ic.status, _srw_stry) * _srw_off)
        @test _agree(rw.coeff, r.coeff) && _agree(rw.loglikelihood, r.loglikelihood)
        # not available: user-supplied draws
        ru, outu = _srw_fit(sp, sfmodel_method(method = :MSLE, draws = rand(MersenneTwister(1), 1, D)), _θ(0.6);
                            integration_check = :when_flagged)
        @test ru.integration_check.status === :not_available
        @test only(_shape(outu)) == "Warning (MSLE): " * head *
            _srw_na("not available: " * ru.integration_check.reason, _srw_stry) * _srw_off
        # above the threshold: no message; the verdict is stored
        rh, outh = _srw_fit(sp, meth, _θ(1.4); integration_check = :when_flagged)
        @test isempty(_shape(outh)) && !rh.shape_check.in_range && rh.shape_check.n_below == 0
        panel && @test !rh.accuracy.flagged && rh.integration_check === nothing
        # shape_warning = false prints no shape message and stores the same verdict
        r0, out0 = _srw_fit(sp, meth, _θ(0.6); shape_warning = false)
        @test isempty(_shape(out0)) && _agree(r0.shape_check, r.shape_check)
    end

    @testset "a family that the table does not cover" begin
        sp = _srw_spec(:HalfNormal)
        meth = sfmodel_method(method = :MCI, n_draws = 128)
        idx = SFrontiers.MCI_Backend._assemble_MCI_spec(sp.mci_spec, meth).idx
        θ = zeros(idx.noise.ln_sigma_v_sq)
        θ[idx.beta] = Xc \ yc
        θ[idx.noise.ln_sigma_v_sq] = log(0.09)
        r, _ = _srw_fit(sp, meth, θ)
        @test r.shape_check === nothing
        # the families without a shape-range or a corner check, under every rule (scale parameters 0 on the log scale)
        for fam in (:HalfNormal, :Exponential, :Rayleigh, :Erlang2), rule in _srw_rules
            spf = _srw_spec(fam)
            mf = sfmodel_method(method = :MCI, n_draws = 128, transformation = rule)
            idf = SFrontiers.MCI_Backend._assemble_MCI_spec(spf.mci_spec, mf).idx
            θf = zeros(idf.noise.ln_sigma_v_sq)
            θf[idf.beta] = Xc \ yc
            θf[idf.noise.ln_sigma_v_sq] = log(0.09)
            rf, _ = _srw_fit(spf, mf, θf)
            @test rf.shape_check === nothing && rf.accuracy.detectors.shape === nothing
            @test rf.accuracy.detectors.degenerate === nothing
        end
        spp = _srw_pspec(:HalfNormal)
        pidx = spp.panel_spec.idx
        θp = zeros(pidx.ln_sigma_v_sq)
        θp[pidx.beta] = [0.6, -0.4]
        θp[pidx.delta] .= 0.5
        θp[pidx.ln_sigma_v_sq] = log(0.09)
        rp, _ = _srw_fit(spp, sfmodel_method(method = :MCI, n_draws = 64), θp)
        @test hasproperty(rp, :shape_check)
        @test rp.shape_check === nothing
    end

    @testset "the full texts" begin
        g = _srw_row(:MCI, :Gamma)
        # the message as a fit prints it after its integration check: `ic` is the check's result (`nothing`
        # when it did not run, here with integration_check = false)
        function _srw_text(e, v; ic = nothing, shape_warning = true)
            dets = (SFA.sf_shape_detector(e, v; default_rule = _srw_rule0(e.method, e.family)), nothing, nothing)
            acc = SFA.sf_accuracy_verdict(ic !== nothing, ic, dets)
            return _srw_capture(() -> SFA.sf_print_accuracy(e.method, acc, ic, dets;
                                                             shape_warning = shape_warning))[2]
        end
        na = (status = :not_available, reason = "the fit used user-supplied draws")
        er = (status = :error, reason = "boom")
        # word for word: the Gamma at its default rule and under :logistic_2_rule
        @test _srw_text(g, 0.42) == "Warning (MCI): The estimated Gamma shape parameter k = 0.42 is below the threshold " *
            "of 0.6. In this range the Gamma density spikes near zero, and the default transformation rule (:expo_rule) " *
            "may place too few draws there, so the simulated log-likelihood, jlms and bc may not be accurate even when " *
            "the fit reports convergence. The integration check was not run for this fit (integration_check = false), " *
            "so its accuracy has not been checked. To check it, refit with integration_check = true; to compare, refit " *
            "with transformation = :logistic_2_rule or with more draws (n_draws). This warning may be turned off with " *
            "sfmodel_fit(..., shape_warning = false); the result still records the shape check in result.shape_check.\n"
        @test _srw_text(SFA.sf_shape_entry(:MCI, :Gamma, :logistic_2_rule), 0.42; ic = (status = :OK,)) ==
            "Note (MCI): The estimated Gamma shape parameter k = 0.42 is below the threshold of 0.6. In this range the " *
            "Gamma density spikes near zero, and the transformation rule :logistic_2_rule may place too few draws " *
            "there, so the simulated log-likelihood, jlms and bc may not be accurate even when the fit reports " *
            "convergence. The integration check of this fit reads OK: the log-likelihood barely changes with four times " *
            "as many draws. If you want to check further, refit with more draws (n_draws), and compare the results. " *
            "This note may be turned off with sfmodel_fit(..., shape_warning = false); the result still records the " *
            "shape check in result.shape_check.\n"
        # every family under every rule, in every form
        for (fam, v, t) in ((:Gamma, 0.42, 0.6), (:Weibull, 0.83, 1.0), (:Lomax, 2.1, 3.0)), rule in _srw_rules
            e = SFA.sf_shape_entry(:MCI, fam, rule)
            w = _srw_try(fam, rule)
            h = _srw_subject(fam) * "= $v is below the threshold of $t. " * _srw_mech(fam, rule)
            @test _srw_text(e, v) == "Warning (MCI): " * h * _srw_off_sentence(w) * _srw_off * "\n"
            @test _srw_text(e, v; ic = (status = :OK,)) == "Note (MCI): " * h * _srw_ok(w) *
                replace(_srw_off, "This warning" => "This note") * "\n"
            for s in (:CAUTION, :FAIL)
                @test _srw_text(e, v; ic = (status = s,)) == "Warning (MCI): " * h * _srw_bad(s, w) * _srw_off * "\n"
            end
            @test _srw_text(e, v; ic = na) == "Warning (MCI): " * h *
                _srw_na("not available: the fit used user-supplied draws", w) * _srw_off * "\n"
            @test _srw_text(e, v; ic = er) == "Warning (MCI): " * h * _srw_na("error: boom", w) * _srw_off * "\n"
            # a message never tells the user to try the rule that the fit already uses
            @test occursin("transformation = :logistic_2_rule", w) == (rule !== :logistic_2_rule)
        end
        # word for word: the MSLE Weibull
        @test _srw_text(_srw_row(:MSLE, :Weibull), 0.83; ic = (status = :CAUTION,)) == "Warning (MSLE): The estimated " *
            "Weibull shape parameter k = 0.83 is below the threshold of 1.0. With a tail this heavy, MSLE may need " *
            "substantially more draws than the default to approximate the exact log-likelihood accurately, even when the " *
            "fit reports convergence. The integration check of this fit reads CAUTION, so the estimates, standard errors " *
            "and efficiency indices may not be accurate. To address this, refit with method = :MCI and transformation = " *
            ":logistic_2_rule, which is generally more accurate for this model, or with substantially more draws. This " *
            "warning may be turned off with sfmodel_fit(..., shape_warning = false); the result still records the shape " *
            "check in result.shape_check.\n"
        # MSLE, both families: their own mechanism and remedy, with the same sentences on the check, in every form
        for (fam, v, t) in ((:Weibull, 0.83, 1.0), (:Lomax, 1.87, 30.0))
            e = _srw_row(:MSLE, fam)
            h = _srw_subject(fam) * "= $v is below the threshold of $t. " * _srw_smech
            @test _srw_text(e, v) == "Warning (MSLE): " * h * _srw_off_sentence(_srw_stry) * _srw_off * "\n"
            for s in (:CAUTION, :FAIL)
                @test _srw_text(e, v; ic = (status = s,)) == "Warning (MSLE): " * h * _srw_bad(s, _srw_stry) * _srw_off * "\n"
            end
            @test _srw_text(e, v; ic = na) == "Warning (MSLE): " * h *
                _srw_na("not available: the fit used user-supplied draws", _srw_stry) * _srw_off * "\n"
            @test _srw_text(e, v; ic = er) == "Warning (MSLE): " * h * _srw_na("error: boom", _srw_stry) * _srw_off * "\n"
            @test _srw_text(e, v; ic = (status = :OK,)) == "Note (MSLE): " * h * _srw_ok(_srw_stry) *
                replace(_srw_off, "This warning" => "This note") * "\n"
        end
        # the verdict alone prints nothing and is the detector's; shape_warning = false prints no message
        v1, o1 = _srw_capture(() -> SFA.sf_shape_check(g, 0.42))
        @test o1 == "" && v1 == SFA.sf_shape_detector(g, 0.42).verdict && v1.in_range
        @test _srw_text(g, 0.42; shape_warning = false) == ""
        @test _srw_text(g, 0.42; ic = (status = :FAIL,), shape_warning = false) == ""
        # a value at or above the threshold: the detector does not fire and nothing is printed
        @test !SFA.sf_shape_detector(g, 0.6).fires && _srw_text(g, 0.6) == ""
        # the Lomax-mean warning: as predict prints it, after a fit, and with shape_warning = false
        _, a = _srw_capture(() -> SFA.sf_warn_lomax_mean(3, 200))
        @test a == "Warning: The Lomax mean E(u) = λ/(α − 1) exists only for α > 1, so the marginal effects on " *
                   "E(u) are undefined where α ≤ 1 and are reported as NaN (3 of 200 observations).\n"
        _, b = _srw_capture(() -> SFA.sf_warn_lomax_mean(3, 200; after_fit = true))
        @test b == chop(a) * " This warning may be turned off with sfmodel_fit(..., shape_warning = false); " *
                   "the marginal effects are NaN there either way.\n"
        _, c = _srw_capture(() -> SFA.sf_warn_lomax_mean(3, 200; shape_warning = false, after_fit = true))
        @test c == ""
    end

    @testset "shape_warning = false" begin
        # cross-sectional MCI Gamma (k = 0.36 with scale 1, σᵥ² = 0.09) and MSLE Lomax (α = 3, λ = 1) below their
        # thresholds: the message by default, none with shape_warning = false, the same verdict and estimates; with
        # the integration check as well (`integration_check = true`)
        for (m, fam, lnshape) in ((:MCI, :Gamma, log(0.6 * _srw_row(:MCI, :Gamma).threshold)),
                                  (:MSLE, :Lomax, log(3.0))), ic in (false, true)
            sp = _srw_spec(fam)
            meth = sfmodel_method(method = m, n_draws = 128)
            θ = _srw_theta(sp, m, fam, lnshape)
            r1, out1 = _srw_fit(sp, meth, θ; integration_check = ic)
            r0, out0 = _srw_fit(sp, meth, θ; integration_check = ic, shape_warning = false)
            @test occursin(" ($m): The estimated", out1)
            @test occursin("sfmodel_fit(..., shape_warning = false)", out1)
            @test !occursin("($m): The estimated", out0)
            @test r0.shape_check.in_range && _agree(r0.shape_check, r1.shape_check)
            @test _agree(r0.coeff, r1.coeff)
            @test _agree(r0.accuracy, r1.accuracy) && _agree(r0.accuracy.detectors.shape, r0.shape_check)
        end
        # panel_TFE MCI Lomax under :logistic_1_rule (50 firms over 5 periods; α = 1.8, λ = 1)
        rngq = Xoshiro(42)
        idq = repeat(1:50, inner = 5)
        Xq = randn(rngq, 250, 2)
        zq = randn(rngq, 250)
        yq = repeat(randn(rngq, 50), inner = 5) .+ Xq * [0.6, -0.4] .+ 0.3 .* randn(rngq, 250) .-
             exp.(0.5 .* zq) .* repeat(abs.(randn(rngq, 50)), inner = 5)
        spq = sfmodel_spec(depvar = yq, frontier = Xq, zvar = zq, id = idq, noise = :Normal, ineff = :Lomax,
                           type = :prod, datatype = :panel_TFE)
        θq = _srw_ptheta(spq, :Lomax, 0.6 * _srw_row(:MCI, :Lomax).threshold)
        mq = sfmodel_method(method = :MCI, n_draws = 64, transformation = :logistic_1_rule)
        r1, out1 = _srw_fit(spq, mq, θq)
        r0, out0 = _srw_fit(spq, mq, θq; shape_warning = false)
        @test occursin("Warning (MCI)", out1)
        @test !occursin("Warning", out0)
        @test r0.shape_check.in_range && _agree(r0.shape_check, r1.shape_check)
        # the Lomax-mean warning of a panel fit (α = 0.8, marginal effects): none with shape_warning = false
        hold = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,))
        r8, out8 = _srw_capture(() -> sfmodel_fit(; spec = spq, method = mq, init = _srw_ptheta(spq, :Lomax, 0.8),
            optim_options = hold, jlms_bc_index = false, marginal = true, shape_warning = false,
            show_table = false, verbose = false))
        @test all(isnan, Matrix(r8.marginal))
        @test !occursin("Warning", out8)
        # :MLE takes the option and ignores it
        rm1, _ = _srw_capture(() -> sfmodel_fit(spec = _srw_spec(:HalfNormal), method = sfmodel_method(method = :MLE),
                                                shape_warning = false, show_table = false, verbose = false))
        @test isfinite(rm1.loglikelihood)
    end
end
