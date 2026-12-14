function results = verify_models(stopTime)
%VERIFY_MODELS Run a short simulation of both packaged models.

if nargin < 1
    stopTime = 1;
end
validateattributes(stopTime, {'numeric'}, ...
    {'scalar', 'real', 'finite', 'nonnegative'}, mfilename, 'stopTime');

evtm_setup();
models = {
    'cooling'
    'heating'
    };

results = repmat(struct( ...
    'Model', '', ...
    'StopTime', stopTime, ...
    'ElapsedSeconds', NaN, ...
    'Status', ''), numel(models), 1);

for k = 1:numel(models)
    fprintf('Verifying %s ...\n', models{k});
    in = Simulink.SimulationInput(models{k});
    in = in.setModelParameter('StopTime', num2str(stopTime, 17));
    started = tic;
    out = sim(in);
    assert(isa(out, 'Simulink.SimulationOutput'), ...
        'Simulation did not return a Simulink.SimulationOutput object.');

    results(k).Model = models{k};
    results(k).ElapsedSeconds = toc(started);
    results(k).Status = 'passed';
    fprintf('  passed in %.1f s\n', results(k).ElapsedSeconds);
end

disp(struct2table(results));
end
