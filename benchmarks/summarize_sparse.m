function s = summarize_sparse(outDir,seed)
%SUMMARIZE_SPARSE Verify fold records and write sparse_summary_<seed>.csv.
% Absent tasks are skipped, but every included task must have all folds.
% Scores and support fractions are unweighted fold means. Maxima are over
% all labels and folds. A union is measured across labels within one fit.
% Figure targets are estimates. Accuracy uses the larger of Figs. 8 and 9.
if nargin < 1 || isempty(outDir), outDir = 'runs'; end
if nargin < 2 || isempty(seed), seed = 17; end
validateattributes(seed,{'numeric'},{'scalar','real','finite','integer','nonnegative','<',2^48});
ds = paccldf_datasets();
names = [ds.names {'data40-10','data80-10','data120-20','data160-20','data400-60','data800-60'}];
rows = [ds.n 500 500 1000 1000 2000 2000];
cols = [72 294 103 260 1185 1449 1001 1004 944 500 1836 499 40 80 120 160 400 800];
labels = [ds.labels 10 10 20 20 60 60];
folds = [ds.folds 5 5 5 5 3 3];
cap = zeros(size(names));
for i = 1:numel(names)
    opts = sparse_policy(names{i},folds(i));
    cap(i) = opts.maxFeatureFraction;
end
s.names = {};
s.selector = '';
s.dependency = '';
s.metrics = ds.metrics;
for i = 1:numel(names)
    name = names{i};
    files = dir(fullfile(outDir,sprintf('%s_%d_*.mat',name,seed)));
    if isempty(files), continue; end
    n = rows(i); d = cols(i); L = labels(i); K = folds(i);
    assert(numel(files)==K,'Incomplete or extra folds for %s.',name);
    order = pacc_order(n,seed);
    edges = (0:K)*floor(n/K) + min(0:K,mod(n,K));
    seen = false(n,1);
    values = zeros(K,8);
    retention = zeros(K,3);
    positives = zeros(K,L);
    budgets = zeros(K,L);
    empties = zeros(1,K);
    nonemptyTraining = false(1,K);
    alt = NaN(K,4);
    for k = 1:K
        file = fullfile(outDir,sprintf('%s_%d_%d.mat',name,seed,k));
        r = load(file);
        selector = 'forward';
        if isfield(r,'selector'), selector = r.selector; end
        if isempty(s.selector), s.selector = selector; end
        assert(strcmp(s.selector,selector),'Mixed feature selection policies.');
        dependency = 'classic';
        if isfield(r,'dependency'), dependency = r.dependency; end
        assert(any(strcmp(dependency,{'adaptive','classic'})),'Unknown dependency policy.');
        if isempty(s.dependency), s.dependency = dependency; end
        assert(strcmp(s.dependency,dependency),'Mixed dependency policies.');
        if k==1
            generator = r.generatorSeed;
            replica = r.reconstructed;
        end
        assert(strcmp(r.name,name) && r.seed==seed && r.fold==k && r.folds==K ...
            && r.dimension==d && r.largeScale==(K==3) && r.maxFeatureFraction==cap(i) ...
            && r.featureCap==max(1,floor(cap(i)*d)) && r.reconstructed==replica ...
            && isequal(r.generatorSeed,generator),'Inconsistent metadata in %s.',file);
        test = edges(k)+1:edges(k+1);
        train = order;
        train(test) = [];
        assert(isequal(r.testIdx,order(test)) && isequal(r.trainIdx,train) ...
            && ~any(seen(r.testIdx)) && isequal(size(r.truth),[numel(test) L]), ...
            'Invalid split in %s.',file);
        seen(r.testIdx) = true;
        positives(k,:) = sum(r.truth,1);
        empties(k) = nnz(~any(r.truth,2));
        if isfield(r,'selector')
            nonemptyTraining(k) = r.nonemptyTraining;
            if r.nonemptyTraining
                assert(all(any(r.feasible,2)),'Constrained MAP returned an empty set.');
                fixed = any(r.reference,2);
            else
                fixed = true(size(r.truth,1),1);
            end
            assert(isequal(r.feasible(fixed,:),r.reference(fixed,:)), ...
                'Diagnostic changed an ineligible row in %s.',file);
            alt(k,:) = PACCLDF_metrics(r.truth,r.feasible);
            assert(all(abs(alt(k,:)-r.feasibleMetrics)<1e-10), ...
                'Diagnostic metrics disagree in %s.',file);
        end
        values(k,:) = [PACCLDF_metrics(r.truth,r.pred) PACCLDF_metrics(r.truth,r.reference)];
        assert(all(abs(values(k,:)-[r.metrics r.referenceMetrics])<1e-10), ...
            'Stored metrics disagree with predictions in %s.',file);
        assert(numel(r.features)==L && numel(r.logitFeatures)==L && numel(r.parents)==L ...
            && isequal(size(r.budget),[1 L]),'Invalid label count in %s.',file);
        budgets(k,:) = r.budget;
        used = false(1,d);
        counts = reshape(cellfun(@numel,r.features),1,[]);
        for j = 1:L
            f = r.features{j}(:);
            assert(all(f>=1 & f<=d & f==floor(f)) && numel(unique(f))==counts(j) ...
                && all(ismember(r.logitFeatures{j}(:),f)),'Invalid support in %s.',file);
            used(f) = true;
        end
        retention(k,:) = [mean(counts) max(counts) nnz(used)]/d;
        assert(isequal(counts,r.featureCount) && all(counts<=min(r.featureCap,r.budget)) ...
            && all(abs(retention(k,:)-[r.meanRetained r.maxRetained r.unionRetained])<1e-12), ...
            'Invalid retained counts or fractions in %s.',file);
    end
    if any(isfinite(alt(:)))
        assert(all(isfinite(alt(:))) && isequal(nonemptyTraining,sum(empties)==empties), ...
            'Diagnostic eligibility disagrees with training labels.');
    end
    assert(all(seen),'Incomplete coverage for %s.',name);
    % Rebuild Eq. (19) independently from the other test folds, whose
    % union is the current training set. No source data files are needed.
    fraction = 0.15;
    if K==3, fraction = 0.05; end
    for k = 1:K
        count = sum(positives,1)-positives(k,:);
        present = count>0;
        beta = zeros(1,L);
        if any(present)
            ir = max(count)./count(present);
            beta(present) = mean(ir)./(ir*(1+std(ir)/mean(ir)));
        end
        expected = min(d,max(1,floor(d*fraction*(1+2*tanh(beta/2)))));
        assert(isequal(expected,budgets(k,:)),'MLIG budget differs in %s fold %d.',name,k);
    end
    j = numel(s.names)+1;
    s.names{j} = name;
    s.folds(j,1) = K;
    if isempty(generator), generator = NaN; end
    s.generatorSeed(j,1) = generator;
    s.reconstructed(j,1) = replica;
    s.sparse(j,:) = mean(values(:,1:4),1);
    s.sparseSD(j,:) = std(values(:,1:4),0,1);
    s.reference(j,:) = mean(values(:,5:8),1);
    s.referenceSD(j,:) = std(values(:,5:8),0,1);
    s.feasible(j,:) = mean(alt,1);
    s.cap(j,1) = cap(i);
    s.meanRetained(j,1) = mean(retention(:,1));
    s.maxRetained(j,1) = max(retention(:,2));
    s.unionRetained(j,1) = mean(retention(:,3));
    s.maxUnion(j,1) = max(retention(:,3));
    if i<=numel(ds.names)
        s.target(j,:) = ds.paper(i,:);
    else
        s.target(j,:) = figure_target(name,fraction);
    end
end
assert(~isempty(s.names),'No benchmark records for seed %d.',seed);
s.delta = s.sparse-s.target;
file = fullfile(outDir,sprintf('sparse_summary_%d.csv',seed));
fid = fopen(file,'w');
assert(fid>=0,'Cannot write %s.',file);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,folds,generator_seed,reconstructed,metric,target,sparse_mean,' ...
    'sparse_sd,reference_mean,reference_sd,delta_target,cap,mean_retained,max_retained,' ...
    'mean_union,max_union\n']);
for j = 1:numel(s.names)
    for m = 1:4
        fprintf(fid,['%s,%d,%d,%.0f,%d,%s,%.6f,%.9f,%.9f,%.9f,%.9f,%.9f,' ...
            '%.4f,%.9f,%.9f,%.9f,%.9f\n'],s.names{j},seed,s.folds(j),s.generatorSeed(j), ...
            s.reconstructed(j),s.metrics{m},s.target(j,m),s.sparse(j,m),s.sparseSD(j,m), ...
            s.reference(j,m),s.referenceSD(j,m),s.delta(j,m),s.cap(j),s.meanRetained(j), ...
            s.maxRetained(j),s.unionRetained(j),s.maxUnion(j));
    end
end
end

function target = figure_target(name,fraction)
docs = fullfile(fileparts(fileparts(mfilename('fullpath'))),'docs');
a = read_csv(fullfile(docs,'synth_targets.csv'),'%s%f%f%f%f%f');
b = read_csv(fullfile(docs,'synth_fig9.csv'),'%s%s%f%f');
u = strcmp(a{1},name) & abs(a{2}-fraction)<1e-10;
v = strcmp(b{1},name) & strcmp(b{2},'pacc_ldf');
assert(nnz(u)==1 && nnz(v)==1,'Missing or ambiguous target for %s.',name);
target = [a{3}(u) max(a{4}(u),b{3}(v)) a{5}(u) a{6}(u)];
assert(all(isfinite(target) & target>=0 & target<=1),'Invalid figure target.');
end

function data = read_csv(file,fmt)
fid = fopen(file,'r');
assert(fid>=0,'Cannot read %s.',file);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
data = textscan(fid,fmt,'Delimiter',',','HeaderLines',1);
end
