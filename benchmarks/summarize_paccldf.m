function summary = summarize_paccldf(outDir,seed)
%SUMMARIZE_PACCLDF Verify fold coverage and recompute scores from predictions.
%   summary = summarize_paccldf('runs',1) writes summary_1.csv. Absent
%   datasets are skipped, but partially evaluated datasets are rejected.
%   Means are unweighted across folds. SD is the sample standard deviation.
%   Wins, ties and losses use three decimals to match the printed table.
%   Deltas use unrounded fold means. These are descriptive comparisons.
if nargin < 2 || isempty(seed), seed = 1; end
ds = paccldf_datasets();
available = false(size(ds.names));
enhanced = nan(numel(ds.names),4);
enhancedSD = enhanced;
reference = enhanced;
referenceSD = enhanced;
seconds = zeros(numel(ds.names),1);
for i = 1:numel(ds.names)
    name = ds.names{i};
    folds = ds.folds(i);
    pattern = sprintf('%s_%d_*.mat',name,seed);
    if isempty(dir(fullfile(outDir,pattern))), continue; end
    n = ds.n(i);
    order = pacc_order(n,seed);
    seen = false(n,1);
    scores = zeros(folds,8);
    for k = 1:folds
        file = fullfile(outDir,sprintf('%s_%d_%d.mat',name,seed,k));
        assert(exist(file,'file')==2,'Missing fold %s.',file);
        r = load(file);
        assert(strcmp(r.name,name) && r.fold==k && r.folds==folds && r.seed==seed, ...
            'Inconsistent metadata in %s.',file);
        first = (k-1)*floor(n/folds)+min(k-1,mod(n,folds))+1;
        last = k*floor(n/folds)+min(k,mod(n,folds));
        assert(isequal(r.testIdx,order(first:last)) && ...
            isequal(r.trainIdx,order([1:first-1 last+1:n])), ...
            'Inconsistent training or test indices in %s.',file);
        assert(~any(seen(r.testIdx)) && isequal(size(r.truth),[numel(r.testIdx) ds.labels(i)]), ...
            'Invalid test set in %s.',file);
        seen(r.testIdx) = true;
        scores(k,:) = [PACCLDF_metrics(r.truth,r.pred) PACCLDF_metrics(r.truth,r.reference)];
        assert(all(abs(scores(k,:)-[r.metrics r.referenceMetrics]) < 1e-10), ...
            'Stored metrics disagree with predictions in %s.',file);
        seconds(i) = seconds(i)+r.trainSeconds+r.predictSeconds;
    end
    assert(all(seen),'Incomplete test coverage for %s.',name);
    available(i) = true;
    enhanced(i,:) = mean(scores(:,1:4),1);
    enhancedSD(i,:) = std(scores(:,1:4),0,1);
    reference(i,:) = mean(scores(:,5:8),1);
    referenceSD(i,:) = std(scores(:,5:8),0,1);
end
assert(any(available),'No benchmark files found for this seed.');
summary.names = ds.names(available);
summary.metrics = ds.metrics;
summary.enhanced = enhanced(available,:);
summary.enhancedSD = enhancedSD(available,:);
summary.reference = reference(available,:);
summary.referenceSD = referenceSD(available,:);
summary.paper = ds.paper(available,:);
summary.paperSD = ds.paperSD(available,:);
summary.seconds = seconds(available);
summary.delta = summary.enhanced-summary.paper;
difference = round(1000*summary.enhanced)-round(1000*summary.paper);
summary.wins = sum(difference>0,1);
summary.ties = sum(difference==0,1);
summary.losses = sum(difference<0,1);
path = fullfile(outDir,sprintf('summary_%d.csv',seed));
fid = fopen(path,'w');
assert(fid>=0,'Cannot open %s for writing.',path);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,folds,metric,paper_mean,paper_sd,reference_mean,reference_sd,' ...
             'enhanced_mean,enhanced_sd,delta_paper,delta_reference,comparison_3dp\n']);
tags = {'loss','tie','win'};
indices = find(available);
for j = 1:numel(indices)
    i = indices(j);
    for m = 1:4
        fprintf(fid,'%s,%d,%d,%s,%.3f,%.3f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%s\n', ...
            ds.names{i},seed,ds.folds(i),ds.metrics{m},ds.paper(i,m),ds.paperSD(i,m), ...
            reference(i,m),referenceSD(i,m),enhanced(i,m),enhancedSD(i,m), ...
            summary.delta(j,m),enhanced(i,m)-reference(i,m),tags{sign(difference(j,m))+2});
    end
end
fprintf('Compared with Table 5 on %d datasets (three decimals)\n',numel(indices));
for m = 1:4
    fprintf('%-12s  mean %.6f  paper %.6f  W/T/L %d/%d/%d\n',ds.metrics{m}, ...
        mean(summary.enhanced(:,m)),mean(summary.paper(:,m)), ...
        summary.wins(m),summary.ties(m),summary.losses(m));
end
end
