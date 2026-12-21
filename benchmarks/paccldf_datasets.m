function ds = paccldf_datasets()
%PACCLDF_DATASETS Benchmark order, sizes and published PACC-LDF results.
%   Sun & Kudo, Multi-Label Classification by Polytree-Augmented Classifier
%   Chains with Label-Dependent Features. Sizes from Table 2, folds from
%   section 7.2, means and standard deviations from Table 5.
ds.names = {'emotions','scene','yeast','birds','genbase','medical','enron', ...
            'languagelog','rcv1s1','corel16k1','bibtex','corel5k'};
ds.n = [593 2407 2417 645 662 978 1702 1460 6000 13766 7395 5000];
ds.labels = [6 6 14 19 27 45 53 75 101 153 159 374];
ds.folds = [5 5 5 5 5 5 5 5 3 3 3 3];
ds.metrics = {'exact_match','accuracy','macro_f1','micro_f1'};
% Columns follow ds.metrics. Each pair is a mean followed by its SD.
paper = [
    .314 .046   .546 .033   .651 .039   .659 .033
    .595 .010   .632 .007   .651 .011   .644 .008
    .125 .080   .394 .146   .303 .054   .506 .161
    .513 .047   .584 .046   .358 .036   .406 .051
    .970 .012   .983 .010   .740 .051   .988 .005
    .679 .019   .758 .018   .360 .019   .805 .019
    .149 .018   .395 .017   .177 .012   .492 .018
    .240 .030   .271 .018   .068 .018   .209 .037
    .145 .013   .274 .012   .209 .006   .350 .011
    .018 .004   .130 .020   .056 .005   .147 .023
    .161 .008   .296 .012   .258 .015   .401 .016
    .014 .004   .111 .011   .040 .006   .167 .015
];
ds.paper = paper(:,1:2:end);
ds.paperSD = paper(:,2:2:end);
end
