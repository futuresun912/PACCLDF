function pacc_test_infer()
%PACC_TEST_INFER Check orientations, MAP and marginals by enumeration.
W = [0 .8 .1; .8 0 .7; .1 .7 0];
pa = pacc_tree(W,2);
assert(isequal(pa{2},[1 3]));
assert(all(cellfun(@numel,pacc_tree(W,1)) <= 1));
assert(isequal(pacc_tree(0,3),{zeros(1,0)}));
W = zeros(8);
W(1,2:end) = 1;
W(2:end,1) = 1;
pa = pacc_tree(W,3);
assert(numel(pa{1}) == 3 && sum(cellfun(@numel,pa)) == 7);

% Unsorted parent indices, multiple colliders, an isolated label and
% both traversal directions for the factor-to-variable messages.
pa = {[4 3],1,[],[],[6 4 7],[],[],[]};
c = {[-1.2;2],-0.7,[],[],[-1.8;3;1.2],[],[],[]};
z = reshape(2*sin(1:40),5,8);
check_enumeration(pa,z,c);
check_enumeration(pa,z(1,:),c);
check_enumeration(pa,1000*z,c);
check_enumeration({[]},[-2;0;1],{[]});

% Greedy prediction starts with a 60% positive root. The joint MAP has
% root=0 because its child's conditional distribution is much sharper.
y = pacc_infer({[],1},[log(1.5) -6],{[],6});
assert(isequal(y,[0 0]));
end

function check_enumeration(pa,z,c)
[n,L] = size(z);
states = mod(floor(bsxfun(@rdivide,(0:2^L-1)',2.^(0:L-1))),2);
joint = ones(n,2^L);
for j = 1:L
    t = z(:,j);
    if ~isempty(pa{j})
        t = t + (states(:,pa{j})*c{j})';
    end
    joint = joint ./ (1+exp(t.*(1-2*states(:,j)')));
end
[y,p] = pacc_infer(pa,z,c);
assert(max(abs(sum(joint,2)-1)) < 1e-12);
assert(max(max(abs(p-joint*states))) < 1e-12);
winner = 1 + y*(2.^(0:L-1))';
assert(max(abs(joint((1:n)' + n*(winner-1))-max(joint,[],2))) < 1e-12);
end
