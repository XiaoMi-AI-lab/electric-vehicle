function out = run_cooling(stopTime)
%RUN_COOLING Simulate the cooling thermal-management model.
%   OUT = RUN_COOLING() uses the stop time saved in the model.
%   OUT = RUN_COOLING(STOPTIME) overrides the stop time in seconds.

if nargin < 1
    stopTime = [];
end

evtm_setup();
in = Simulink.SimulationInput('cooling');

if ~isempty(stopTime)
    validateattributes(stopTime, {'numeric'}, ...
        {'scalar', 'real', 'finite', 'nonnegative'}, mfilename, 'stopTime');
    in = in.setModelParameter('StopTime', num2str(stopTime, 17));
end

out = sim(in);
end
