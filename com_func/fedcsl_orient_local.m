function A = fedcsl_orient_local(dataset, cpm)
% Wrapper for FedCSL Step 3: local hill-climbing restricted to the skeleton.

if ~issparse(cpm)
    cpm = sparse(cpm);
end

LocalScorer = bdeulocalscorer(dataset, max(dataset));
HillClimber = hillclimber(LocalScorer, 'CandidateParentMatrix', cpm);
A = full(HillClimber.learnstructure());  % <-- full() converts sparse to dense

end