# The transformation rule that a result stores. An MCI fit, cross-sectional or panel_TFE, stores the rule it used
# as a Symbol, also when it set none (then the default rule of its family); an MSLE fit stores none (`nothing`).
# A result that holds `nothing`, as one saved by a version before 2.1.0 does, is read by `predict` and `lrtest`
# with the default rules of those versions, which `MCI_Backend._DEFAULT_RULES_BEFORE_V2_1` records. Every fit is
# held at its start values (no warmstart, no Newton iteration), so the data only define the model, and runs
# without the integration check.

using Test
using SFrontiers
using Random
using Optim: Newton

isdefined(@__MODULE__, :_agree) || include(joinpath(@__DIR__, "close_enough.jl"))

@testset "the transformation rule a result stores" begin
    MB = SFrontiers.MCI_Backend
    PBK = SFrontiers.Panel_Backend
    fams = (:Exponential, :HalfNormal, :TruncatedNormal, :Weibull, :Lognormal, :Lomax, :Rayleigh, :Gamma,
            :Erlang2, :Erlang3, :Erlang4)
    rules = (:expo_rule, :logistic_1_rule, :logistic_2_rule)

    # The value of f(), with what it prints kept out of the log.
    function _str_quiet(f)
        old = stdout
        path, io = mktemp()
        local ret
        redirect_stdout(io)
        try
            ret = f()
        finally
            flush(io); redirect_stdout(old); close(io)
        end
        rm(path; force = true)
        return ret
    end
    _str_meth(m, rule) = rule === nothing ? sfmodel_method(method = m, n_draws = 32) :
                                            sfmodel_method(method = m, n_draws = 32, transformation = rule)
    # one optimizer setting for every fit, so that two results hold the same solver object
    str_opt = sfmodel_opt(main_solver = Newton(), main_opt = (iterations = 0,))
    _str_held(sp, m, rule) = _str_quiet(() -> sfmodel_fit(spec = sp, method = _str_meth(m, rule),
        init = sfmodel_init(spec = sp), optim_options = str_opt,
        marginal = false, show_table = false, verbose = false, shape_warning = false, integration_check = false))
    # a rule other than the default rule `d`
    _str_other(d) = d === :logistic_2_rule ? :logistic_1_rule : :logistic_2_rule
    # every stored field of two results agrees (the internal spec field by field)
    function _str_same(a, b)
        na, nb = getfield(a, :nt), getfield(b, :nt)
        propertynames(na) == propertynames(nb) || return false
        for k in propertynames(na)
            x, y = getproperty(na, k), getproperty(nb, k)
            if k === :model
                all(_agree(getfield(x, f), getfield(y, f)) for f in fieldnames(typeof(x))) || return false
            elseif k === :list
                keys(x) == keys(y) || return false
                for (kk, v) in x
                    kk === :model && continue          # the same object as `model`
                    _agree(v, y[kk]) || return false
                end
            else
                _agree(x, y) || return false
            end
        end
        return true
    end
    # the result `r` as a version before 2.1.0 stored it at the default rule: `nothing` in every place
    function _str_nothing(r)
        nt = getfield(r, :nt)
        m = nt.model
        m0 = PBK._PanelInternalSpec{eltype(m.y_tilde)}(
            (f === :transformation ? nothing : getfield(m, f) for f in fieldnames(typeof(m)))...)
        list = copy(nt.list)
        list[:transformation] = nothing
        list[:model] = m0
        return SFrontiers.SFResult(merge(nt, (transformation = nothing, model = m0, list = list)),
                                   getfield(r, :backend), getfield(r, :spec))
    end

    # panel_TFE data: 50 firms over 5 periods
    rng = MersenneTwister(2209)
    NF, Tp = 50, 5
    id = repeat(1:NF, inner = Tp)
    xp = randn(rng, NF * Tp)
    zp = randn(rng, NF * Tp)
    yp = repeat(randn(rng, NF), inner = Tp) .+ 0.5 .* xp .+ 0.3 .* randn(rng, NF * Tp) .-
         exp.(0.3 .* zp) .* repeat(abs.(randn(rng, NF)), inner = Tp)
    Xp = reshape(xp, :, 1)
    _str_pspec(fam) = sfmodel_spec(depvar = yp, frontier = Xp, zvar = zp, id = id, noise = :Normal, ineff = fam,
                                   type = :prod, datatype = :panel_TFE)
    # cross-sectional data: 200 observations
    Xc = hcat(ones(200), randn(rng, 200))
    yc = Xc * [1.0, 0.5] .+ 0.3 .* randn(rng, 200) .- abs.(randn(rng, 200))
    _str_cspec(fam) = sfmodel_spec(depvar = yc, frontier = Xc, noise = :Normal, ineff = fam, type = :prod)

    @testset "the default rules of the versions before 2.1.0" begin
        # written out: a change of a default rule must not move this table
        @test MB._DEFAULT_RULES_BEFORE_V2_1 == (
            Exponential = :expo_rule, Weibull = :expo_rule, Gamma = :expo_rule, Rayleigh = :expo_rule,
            Erlang2 = :expo_rule, Erlang3 = :expo_rule, Erlang4 = :expo_rule,
            HalfNormal = :logistic_1_rule, TruncatedNormal = :logistic_1_rule, Lognormal = :logistic_1_rule,
            Lomax = :logistic_1_rule)
        @test MB._default_rule_before_v2_1(:Lomax) === :logistic_1_rule
        for fam in fams
            old = MB._default_rule_before_v2_1(fam)
            @test old === MB._DEFAULT_RULES_BEFORE_V2_1[fam]
            # the rule of the present tables, except for the Lomax
            @test (old === MB.default_transformation_rule(fam)) == (fam !== :Lomax)
            @test (old === PBK.default_panel_transformation(PBK.PANEL_INEFF_MODELS[fam]())) == (fam !== :Lomax)
        end
        @test_throws ErrorException MB._default_rule_before_v2_1(:Unknown)
        # the panel computation takes a rule, never `nothing`
        pm = PBK.PanelModel(PBK.NormalNoise_Panel(), PBK.Lomax_Panel())
        @test_throws ErrorException PBK.resolve_panel_transformation(nothing, pm)
        @test PBK.resolve_panel_transformation(:logistic_2_rule, pm) === PBK.PANEL_TRANSFORMATIONS[:logistic_2_rule]
    end

    @testset "cross-sectional MCI results store the rule of the fit" begin
        for fam in fams
            d = MB.default_transformation_rule(fam)
            r = _str_held(_str_cspec(fam), :MCI, nothing)
            @test r.model.transformation === d
            @test SFrontiers._mci_rule(r) === d
        end
        @test _str_held(_str_cspec(:Lomax), :MCI, nothing).model.transformation === :logistic_2_rule
        r1 = _str_held(_str_cspec(:Lomax), :MCI, :logistic_1_rule)
        @test r1.model.transformation === :logistic_1_rule
        @test SFrontiers._mci_rule(_str_held(_str_cspec(:Lomax), :MSLE, nothing)) === nothing
    end

    @testset "panel_TFE results store the rule of the fit" begin
        for fam in fams
            d = PBK.default_panel_transformation(PBK.PANEL_INEFF_MODELS[fam]())
            sp = _str_pspec(fam)
            r0 = _str_held(sp, :MCI, nothing)
            # the default rule of the family, as a Symbol, in every place
            @test r0.transformation === d
            @test r0.model.transformation === d
            @test r0.list[:transformation] === d
            @test SFrontiers._mci_rule(r0) === d
            # no number changes: the fit equals the fit that passes the default rule, in every stored field
            rd = _str_held(sp, :MCI, d)
            @test rd.transformation === d
            @test _str_same(r0, rd)
            # a fit that passes another rule holds that rule
            ro = _str_held(sp, :MCI, _str_other(d))
            @test ro.transformation === _str_other(d) && ro.model.transformation === _str_other(d)
            # an MSLE fit holds no rule
            if fam !== :Gamma
                rm_ = _str_held(sp, :MSLE, nothing)
                @test rm_.transformation === nothing && rm_.model.transformation === nothing
                @test rm_.list[:transformation] === nothing && SFrontiers._mci_rule(rm_) === nothing
            end
            # a result that holds `nothing` is read with the default rule of the versions before 2.1.0
            @test SFrontiers._mci_rule(_str_nothing(r0)) === MB._DEFAULT_RULES_BEFORE_V2_1[fam]
        end
        @test PBK.default_panel_transformation(PBK.Lomax_Panel()) === :logistic_2_rule
    end

    @testset "a saved Lomax result that holds nothing" begin
        sp = _str_pspec(:Lomax)
        r0 = _str_held(sp, :MCI, nothing)               # :logistic_2_rule
        r1 = _str_held(sp, :MCI, :logistic_1_rule)
        rn = _str_nothing(r0)
        @test SFrontiers._mci_rule(rn) === :logistic_1_rule
        @test _agree(rn.coeff, r1.coeff)
        _str_pred(r) = _str_quiet(() -> predict(r; frontier = Xp, zvar = reshape(zp, :, 1), depvar = yp, id = id,
                                                what = :jlms))
        jn, j1, j0 = _str_pred(rn), _str_pred(r1), _str_pred(r0)
        @test _agree(jn, j1)
        @test !isequal(jn, j0)
        @test _agree(j1, r1.jlms) && _agree(j0, r0.jlms)
        # lrtest sees the two rules as different
        @test "transformation logistic_1_rule vs logistic_2_rule" in SFrontiers._draw_differences(rn, r0)
        @test !any(occursin("transformation", s) for s in SFrontiers._draw_differences(r1, rn))
        lr = @test_logs (:warn, r"not computed with the same draws") match_mode = :any lrtest(rn, r0; dof = 1)
        @test occursin("transformation logistic_1_rule vs logistic_2_rule", lr.simulation_note)

        # the cross-sectional fallback: a result whose model holds no rule is read with the same table
        spc = _str_cspec(:Lomax)
        c0 = _str_held(spc, :MCI, nothing)
        c1 = _str_held(spc, :MCI, :logistic_1_rule)
        m = c0.model
        nt = getfield(c0, :nt)
        cn = SFrontiers.SFResult(merge(nt, (model = (; (f => getfield(m, f) for f in fieldnames(typeof(m))
                                                         if f !== :transformation)...),)),
                                 getfield(c0, :backend), getfield(c0, :spec))
        _str_cpred(r) = _str_quiet(() -> predict(r; frontier = Xc, depvar = yc, what = :jlms))
        @test _agree(_str_cpred(cn), _str_cpred(c1))
        @test !isequal(_str_cpred(cn), _str_cpred(c0))
    end
end
