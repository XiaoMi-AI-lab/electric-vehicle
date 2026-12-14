function out = run_heating(stopTime)
%RUN_HEATING Simulate the heating thermal-management model.
%   OUT = RUN_HEATING() uses the stop time saved in the model.
%   OUT = RUN_HEATING(STOPTIME) overrides the stop time in seconds.

if nargin < 1
    stopTime = [];
end

evtm_setup();
in = Simulink.SimulationInput('heating');

if ~isempty(stopTime)
    validateattributes(stopTime, {'numeric'}, ...
        {'scalar', 'real', 'finite', 'nonnegative'}, mfilename, 'stopTime');
    in = in.setModelParameter('StopTime', num2str(stopTime, 17));
end

out = sim(in);
end
