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
test_prediction_paths();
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

function test_prediction_paths()
% Compare output-sensitive inference with full evaluation of every channel.
t = (1:80)';
X = sin(t*(1:22)/8)+cos(t*(1:22)/5);
labels = [X(:,3)>0 X(:,1)>.2 X(:,4)<-.4 mod(t,3)==0 t==1 t==0 t>0];
for mode={'sparse','direct','reference','enhanced'}
    for binary=[false true]
        Z = X;
        if binary, Z = sparse(double(X>.45)); end
        m = PACCLDF_train(Z,labels,struct('mode',mode{1},'kernelLimit',24));
        if strcmp(mode{1},'enhanced')
            % Exercise the neighbour cutoff even if calibration drops it.
            m.calibration.weights = [.1 .35 .55];
        end
        compare_outputs(m,Z(1:19,:));
    end
end
% Force each optional branch so tests do not depend on validation ties.
Y = mod(t,5)==(0:4);
m = PACCLDF_train(X,Y);
assert(isfield(m,'region'));
m.calibration.one = true;
m.calibration.region = true;
m.calibration.setBonus = 0;
compare_outputs(m,X(1:19,:));
m.calibration.region = false;
m.calibration.one = false;
m.calibration.weights = [1 0 0];
compare_outputs(m,X(1:19,:));
m.calibration.weights = [.1 .05 .85];
compare_outputs(m,X(1:19,:));
for invalid={0,-1,1.5,Inf,NaN,[1 2]}
    expect_failure(@() PACCLDF_predict(m,X,invalid{1}));
end
% Exercise the largest supported parent state table and byte backpointers.
pa = {[],[],[],[],[],[],1:6};
base = [ones(1,6)*10 0; -ones(1,6)*10 0];
w = {[],[],[],[],[],[],ones(6,1)};
[map,post,alt] = pacc_infer(pa,base,w);
[skipped,p] = pacc_infer(pa,base,w,false);
assert(isempty(skipped) && isequal(post,p));
assert(all(map(1,:)==1) && all(map(2,:)==0) && all(any(alt,2)));
end

function compare_outputs(m,X)
[map,ch,alt] = pacc_channels(m,full(X));
if isfield(m,'sets')
    [pred,scores] = pacc_decode(ch,m.calibration,m);
else
    pred = map;
    scores = ch{1};
end
for batch={[],1,7,128}
    sizeArg = batch{1};
    a = PACCLDF_predict(m,X,sizeArg);
    [b,s] = PACCLDF_predict(m,X,sizeArg);
    [c,t,r] = PACCLDF_predict(m,X,sizeArg);
    [d,u,v,w] = PACCLDF_predict(m,X,sizeArg);
    assert(isequal(pred,a,b,c,d) && strcmp(class(pred),class(a)));
    assert(isequal(map,r,v) && isequal(alt,w));
    assert(max(abs([s(:);t(:);u(:)]-repmat(scores(:),3,1)))<1e-10);
end
end
