using EpiBranch, Distributions, Test

@testset "BranchingProcess convenience constructors share one keyword set" begin
    ic = IntroducedCases(times = [3.0])
    cal = Steps([5.0], [1.0, 0.5])
    M = [0.5 0.2; 0.2 0.5]
    dist_fn = R -> NegBin(R, 0.5)
    gt = Gamma(2.0, 3.0)
    contacts = [10.0 1.0; 4.0 2.0]

    models = [
        BranchingProcess(NegBin(0.8, 0.5), gt; introductions = ic, calendar = cal),
        BranchingProcess(NegBin(0.8, 0.5); introductions = ic, calendar = cal),
        BranchingProcess(M, dist_fn, gt; introductions = ic, calendar = cal),
        BranchingProcess(contacts, 0.05, 5.0, dist_fn, gt; introductions = ic, calendar = cal),
        BranchingProcess(
            FrequencyDependent(contacts), 0.05, 5.0, dist_fn, gt;
            introductions = ic, calendar = cal
        ),
        BranchingProcess(
            ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.5)), gt;
            introductions = ic, calendar = cal
        ),
        BranchingProcess(
            ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.5));
            introductions = ic, calendar = cal
        ),
    ]
    for m in models
        @test length(m.introductions) == 1
        @test m.infectiousness[1].calendar !== nothing
    end

    @test_throws ArgumentError BranchingProcess(
        ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.5)), gt;
        introductions = IntroductionHazard(rate = 0.1)
    )
    @test BranchingProcess(
        ClusterMixed(R -> NegBin(R, 0.5), Gamma(2.0, 0.5)), gt;
        type_labels = ["a"]
    ).type_labels == ["a"]
end
