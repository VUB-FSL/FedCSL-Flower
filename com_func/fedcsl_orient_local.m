function A = fedcsl_orient_local(dataset, cpm)
% Wrapper para Step 3 de FedCSL: hill-climbing local restringido al skeleton.

if ~issparse(cpm)
    cpm = sparse(cpm);
end

LocalScorer = bdeulocalscorer(dataset, max(dataset));
HillClimber = hillclimber(LocalScorer, 'CandidateParentMatrix', cpm);
A = full(HillClimber.learnstructure());  % <-- full() convierte sparse a denso

end