function pacc_test_sparse()
% Test direct local supports. Joint MAP, marginals and set corrections
% deliberately transfer information across labels and are tested separately.
t=(1:56)';
Z=sin(t*(1:24)/7)+cos(t*(1:24)/11);
Y=[Z(:,1)>1 Z(:,3)<-.8 mod(t,8)==0 t<0 t>0];
rare=Y; rare(1:36,:)=0;
for i=1:4
    X=Z; target=Y;
    if i==1, X=double(Z>1); end
    if i==2, target=rare; end
    if i==3, target=double(mod(t,4)==(0:3)); end
    if i==4, X=Z.*(1:24); end
    m=PACCLDF_train(X,target);
    assert(strcmp(m.options.mode,'sparse'));
    assert(all(m.sparsity.count<=min(m.budget,floor(.2*size(X,2)))));
    assert(m.sparsity.unionFraction>=m.sparsity.maxFraction);
    [P,S]=PACCLDF_predict(m,X);
    assert(isequal(P(1,:),PACCLDF_predict(m,X(1,:))) && all(isfinite(S(:))));
    [u,v]=pacc_sparse_scores(m.local,X,m.features);
    z=pacc_logits(m.node,X);
    if isfield(m.local,'prototype')
        [~,h]=pacc_prototype_scores(m.local.prototype,X);
    end
    for j=1:size(target,2)
        unused=setdiff(1:size(X,2),m.features{j});
        assert(isempty(intersect(unused,m.logitFeatures{j})));
        alt=X; alt(:,unused)=alt(:,unused)+100;
        [uu,vv]=pacc_sparse_scores(m.local,alt,m.features);
        zz=pacc_logits(m.node,alt);
        assert(max(abs(u(:,j)-uu(:,j)))<1e-10 && max(abs(v(:,j)-vv(:,j)))<1e-10);
        assert(max(abs(z(:,j)-zz(:,j)))<1e-10);
        if isfield(m.local,'prototype')
            [~,hh]=pacc_prototype_scores(m.local.prototype,alt);
            assert(max(abs(h(:,j)-hh(:,j)))<1e-10);
        end
    end
end
end
