function pacc_test_singleton()
% Verify against conditional likelihoods evaluated at each singleton.
pa = {[4 3],1,[],[],[6 4 7],[],[],[]};
c = {[-1.2;2],-0.7,[],[],[-1.8;3;1.2],[],[],[]};
z = reshape(2*sin(1:40),5,8);
check(pa,z,c);
check(pa,z(1,:),c);
check(pa,1000*z,c);
check(pa,0*z,c);
check({[]},[-2;0;1],{[]});
check({[],[]},zeros(4,2),{[],[]});
end

function check(pa,z,c)
[n,L] = size(z);
joint = zeros(n,L);
for k=1:L
    for j=1:L
        t = z(:,j);
        hit = find(pa{j}==k);
        if ~isempty(hit), t=t+c{j}(hit); end
        s = (1-2*(j==k))*t;
        joint(:,k) = joint(:,k) - max(s,0) - log1p(exp(-abs(s)));
    end
end
[one,probs] = pacc_singleton(pa,z,c);
mass = exp(joint-max(joint,[],2));
ref = mass./sum(mass,2);
assert(all(sum(one,2)==1));
assert(max(abs(sum(joint.*one,2)-max(joint,[],2)))<1e-10);
assert(max(abs(ref(:)-probs(:)))<1e-10);
end
