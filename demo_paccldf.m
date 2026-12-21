function scores = demo_paccldf()
%DEMO_PACCLDF Run a small deterministic example with no files or toolboxes.
x = (1:360)';
X = [sin(x*.17) cos(x*.13) sin(x*.073) cos(x*.075) sin(x*.43)];
a = X(:,1)+0.4*X(:,3)>0;
b = X(:,2)>0.3;
Y = [a b (a & b) (X(:,4).*X(:,5)>0.1)];
model = PACCLDF_train(X(1:270,:),Y(1:270,:));
[pred,~,map] = PACCLDF_predict(model,X(271:end,:));
scores = [PACCLDF_metrics(Y(271:end,:),map); PACCLDF_metrics(Y(271:end,:),pred)];
fprintf('Direct support per label: %.1f%% mean, %.1f%% maximum, %.1f%% union\n', ...
    100*model.sparsity.meanFraction,100*model.sparsity.maxFraction,100*model.sparsity.unionFraction);
fprintf('Synthetic example     Exact   Jaccard  Macro-F1  Micro-F1\n');
fprintf('Local MAP            %6.3f   %6.3f    %6.3f    %6.3f\n',scores(1,:));
fprintf('Sparse               %6.3f   %6.3f    %6.3f    %6.3f\n',scores(2,:));
end
