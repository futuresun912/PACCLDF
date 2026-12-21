function test_paccldf()
%TEST_PACCLDF Toolbox-free regression and inference checks.
pacc_test_infer();
pacc_test_nonempty();
pacc_test_singleton();
pacc_test_lift();
pacc_test_region();
assert(isequal(pacc_order(10,1)',[7 10 8 9 5 3 1 4 2 6]));
assert(isequal(PACCLDF_metrics(zeros(2),zeros(2)),[1 1 0 0]));
v = PACCLDF_metrics([1 0 0;0 1 0;0 0 0],[1 1 0;0 1 0;0 0 0]);
assert(max(abs(v-[2/3 5/6 5/9 4/5]))<1e-12);

% One relevant binary feature, one irrelevant, two redundant copies.
Y = repmat([0;1;0;1],30,1);
X = [repmat([0;0;1;1],30,1) Y 1-Y Y];
m = PACCLDF_train(X,Y,struct('featureFraction',1,'mode','reference'));
assert(isequal(m.features{1},2) && isempty(m.parents{1}));
assert(isequal(double(PACCLDF_predict(m,X)),Y));

% Sparse samples, a rare label and two constant columns. Predictions for
% each observation must be invariant to unrelated prediction batch rows.
Y = [Y X(:,1) Y.*X(:,1) (1:120)'==1 ones(120,1) zeros(120,1)];
state = rng;
m = PACCLDF_train(sparse(X),sparse(Y),struct('mode','enhanced'));
assert(m.sparsity.meanFraction==1);
assert(isequal(state,rng));
[p,s,r] = PACCLDF_predict(m,X);
ref = PACCLDF_train(X,Y,struct('mode','reference'));
assert(isequal(r,PACCLDF_predict(ref,X)));
assert(isequal(p(1,:),PACCLDF_predict(m,X(1,:))));
assert(all(p(:,5)) && ~any(p(:,6)) && all(isfinite(s(:))));
assert(all(s(:)>=0 & s(:)<=1+1e-12));
assert(all(cellfun(@numel,m.parents)<=3));

% Exercise the large-label branch, primal ridge and subset-of-centres path.
for limit = [1 5]
    alt = PACCLDF_train(X,Y,struct('largeScale',true,'kernelLimit',limit,'mode','enhanced'));
    [a,b] = PACCLDF_predict(alt,X(1:5,:));
    assert(isequal(size(a),[5 6]) && all(isfinite(b(:))));
end
tiny = PACCLDF_train([1 2],[1 0]);
assert(isequal(double(PACCLDF_predict(tiny,[0 0])),[1 0]));
expect_failure(@() PACCLDF_train(X,Y(1:end-1,:)));
expect_failure(@() PACCLDF_train(X,2*Y));
expect_failure(@() PACCLDF_train(X,Y,struct('invalid',1)));
expect_failure(@() PACCLDF_train(X,Y,struct('selector','invalid')));
expect_failure(@() PACCLDF_train(X,Y,struct('dependency','invalid')));
expect_failure(@() PACCLDF_train(X,Y,struct('maxParents',7)));
expect_failure(@() PACCLDF_predict(m,zeros(1,7)));
expect_failure(@() PACCLDF_metrics(Y,Y+1));
expect_failure(@() PACCLDF_train(X,Y,struct('maxFeatureFraction',0)));
expect_failure(@() PACCLDF_train(X,Y,struct('maxFeatureFraction',1.1)));
% Small label space with perfect node decisions selects the MAP-only refit.
m = PACCLDF_train(X,Y(:,1),struct('maxFeatureFraction',0.25));
assert(m.calibration.useMAP && ~isfield(m,'local'));
assert(m.sparsity.maxFraction==.25 && m.sparsity.unionFraction==.25);
[p,~,r] = PACCLDF_predict(m,X);
assert(isequal(p,r) && isequal(double(p),Y(:,1)));
pacc_test_sparse();
pacc_test_selection();
fprintf('PACCLDF checks passed.\n');
end

function expect_failure(f)
try
    f();
catch
    return
end
error('PACCLDF:Test','Expected the operation to reject invalid arguments.');
end
