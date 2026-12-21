function pacc_test_selection()
%PACC_TEST_SELECTION Hold the label graph fixed across four policies.
t = (1:84)';
X = sin(t*(1:36)/19)+cos(t*(1:36)/7);
X(:,end) = X(:,2);
Y = [X(:,1)>.2 X(:,2)>0 X(:,1)>.3 X(:,6)>.5 t<1 t>0];
for input = {X,double(X>.4),[X X X]}
    Z = input{1};
    opts = struct('mode','direct','maxFeatureFraction',0.18);
    screen = opts;
    screen.selector = 'screen';
    a = PACCLDF_train(Z,Y,screen);
    assert(~isfield(a,'local') && a.calibration.validationRows==0);
    for policy = {'regularized','backward','forward','screen'}
        opts.selector = policy{1};
        b = PACCLDF_train(Z,Y,opts);
        assert(isequal(a.parents,b.parents));
        assert(all(b.sparsity.count<=min(b.budget,floor(.18*size(Z,2)))));
        if strcmp(policy{1},'regularized') || strcmp(policy{1},'backward')
            assert(all(b.sparsity.count>=ceil(.8*a.sparsity.count)));
        end
        if ~strcmp(policy{1},'regularized')
            for j=1:size(Y,2)
                assert(all(ismember(b.features{j},a.features{j})));
            end
        end
        assert(all(b.sparsity.count(end-1:end)==0));
        [u,~,v,q] = PACCLDF_predict(b,Z);
        assert(isequal(u,v) && all(any(q,2)));
        if strcmp(policy{1},'regularized')
            ext = opts;
            ext.mode = 'sparse';
            c = PACCLDF_train(Z,Y,ext);
            [~,~,map,constrained] = PACCLDF_predict(c,Z);
            assert(isequal(c.logitFeatures,b.features) && isequal(v,map));
            assert(isequal(q,constrained) && all(c.sparsity.count>=b.sparsity.count));
        end
    end
end
% Removing all raw inputs must be possible when no features vary.
b = PACCLDF_train(ones(84,3),Y,struct('mode','direct'));
assert(~any(b.sparsity.count));
% Compare the observation-space solve with an independent feature-space solve.
Z = X(1:20,:);
T = double(Y(1:20,:));
B = pacc_joint_gain(Z,T,ones(size(Z,2),size(T,2)));
Z = Z-mean(Z,1);
Z = Z./sqrt(max(eps,mean(Z.^2,1)));
T = T-mean(T,1);
G = Z'*Z+5*eye(size(Z,2));
W = G\(Z'*T);
exact = .5*(diag(G).*W.^2)./max(eps,sum(T.^2,1));
assert(max(abs(B(:)-exact(:)))<1e-9);
end
