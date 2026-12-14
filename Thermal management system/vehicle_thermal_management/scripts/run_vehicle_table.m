function [points, outputs] = run_vehicle_table(inputFile, outputDir, options)
%RUN_VEHICLE_TABLE Run cooling/heating SLX cases defined by a vehicle table.
% Required columns: mode, ambient_temp_degC.
% Optional columns: case_id, setpoint_degC, ac_on, recirculation_on,
% occupants, stop_time_s, settle_window_s, useful_heat_signal.
% Generated lookup maps are candidates. They must be reviewed before they
% replace the authoritative COP_agent_*.xlsx interface files.

arguments
    inputFile (1, 1) string
    outputDir (1, 1) string = fullfile(evtm_setup(), "results", "generated")
    options.SaveSimulationOutputs (1, 1) logical = false
    options.WriteCsvMaps (1, 1) logical = false
end

projectDir = evtm_setup();
cases = readtable(inputFile, TextType="string", VariableNamingRule="preserve");
required = ["mode", "ambient_temp_degC"];
missing = setdiff(required, string(cases.Properties.VariableNames));
assert(isempty(missing), "EVTM:MissingInputColumns", ...
    "Input table is missing: %s", strjoin(missing, ", "));

if ~isfolder(outputDir), mkdir(outputDir); end
outputs = cell(height(cases), 1);
rows = repmat(localEmptyRow(), height(cases), 1);

for k = 1:height(cases)
    mode = lower(strtrim(string(cases{k, "mode"})));
    assert(any(mode == ["cooling", "heating"]), ...
        "EVTM:InvalidMode", "Row %d mode must be cooling or heating.", k);
    model = mode;
    ambient = double(cases{k, "ambient_temp_degC"});
    validateattributes(ambient, {'numeric'}, {'scalar','real','finite'});

    in = Simulink.SimulationInput(model);
    scenario = model + "/Scenario/";
    in = in.setBlockParameter(scenario + "Temperature [degC]", ...
        "Value", num2str(ambient, 17));
    in = in.setVariable("cabin_T_init", ambient, Workspace=model);
    in = in.setVariable("coolant_T_init", ambient, Workspace=model);
    in = in.setVariable("battery_T_init", ambient, Workspace=model);

    in = localSetOptionalBlock(in, cases, k, "setpoint_degC", ...
        scenario + "Temperature Setpoint [degC]");
    in = localSetOptionalBlock(in, cases, k, "ac_on", ...
        scenario + "AC On//Off");
    in = localSetOptionalBlock(in, cases, k, "recirculation_on", ...
        scenario + "Recirculation On//Off");
    in = localSetOptionalBlock(in, cases, k, "occupants", ...
        scenario + "Number of Occupants");

    stopTime = localNumeric(cases, k, "stop_time_s", localDefaultStop(mode));
    settleWindow = localNumeric(cases, k, "settle_window_s", min(300, stopTime));
    validateattributes(stopTime, {'numeric'}, {'scalar','real','finite','positive'});
    validateattributes(settleWindow, {'numeric'}, ...
        {'scalar','real','finite','positive','<=',stopTime});
    in = in.setModelParameter("StopTime", num2str(stopTime, 17));

    outputs{k} = sim(in);
    heatSignal = localString(cases, k, "useful_heat_signal", ...
        localDefaultHeatSignal(mode));
    q = localMeanTail(outputs{k}.get(heatSignal), settleWindow);
    p = localMeanTail(outputs{k}.get("Power_comp"), settleWindow);
    assert(isfinite(q) && isfinite(p) && abs(p) > eps, ...
        "EVTM:InvalidCopInputs", ...
        "Row %d returned invalid steady heat/power values.", k);

    rows(k).case_id = localString(cases, k, "case_id", "case_" + k);
    rows(k).mode = mode;
    rows(k).ambient_temp_degC = ambient;
    rows(k).useful_heat_signal = heatSignal;
    if mode == "cooling"
        rows(k).heat_flow_W = -abs(q);
    else
        rows(k).heat_flow_W = abs(q);
    end
    rows(k).compressor_power_W = abs(p);
    rows(k).COP = abs(q) / abs(p);
    rows(k).stop_time_s = stopTime;
    rows(k).settle_window_s = settleWindow;
end

points = struct2table(rows);
writetable(points, fullfile(outputDir, "thermal_cop_points.csv"));
if options.SaveSimulationOutputs
    save(fullfile(outputDir, "thermal_simulation_outputs.mat"), ...
        "points", "outputs", "inputFile", "projectDir", "-v7.3");
end
export_cop_maps(points, outputDir, WriteCsv=options.WriteCsvMaps);
end

function row = localEmptyRow()
row = struct("case_id", "", "mode", "", "ambient_temp_degC", NaN, ...
    "useful_heat_signal", "", "heat_flow_W", NaN, ...
    "compressor_power_W", NaN, "COP", NaN, "stop_time_s", NaN, ...
    "settle_window_s", NaN);
end

function in = localSetOptionalBlock(in, cases, row, column, blockPath)
if ismember(column, string(cases.Properties.VariableNames))
    value = cases{row, column};
    if ~(ismissing(value) || (isnumeric(value) && isnan(value)))
        in = in.setBlockParameter(blockPath, "Value", num2str(double(value), 17));
    end
end
end

function value = localNumeric(cases, row, column, defaultValue)
if ismember(column, string(cases.Properties.VariableNames))
    raw = cases{row, column};
    if ~(ismissing(raw) || (isnumeric(raw) && isnan(raw)))
        value = double(raw);
        return
    end
end
value = defaultValue;
end

function value = localString(cases, row, column, defaultValue)
if ismember(column, string(cases.Properties.VariableNames))
    raw = string(cases{row, column});
    if ~ismissing(raw) && strlength(strtrim(raw)) > 0
        value = strtrim(raw);
        return
    end
end
value = string(defaultValue);
end

function value = localDefaultStop(mode)
if mode == "cooling", value = 3600; else, value = 1800; end
end

function name = localDefaultHeatSignal(mode)
% Cooling cabin useful heat is evaporator heat; heating coolant useful heat
% is chiller heat. Override per row when the project boundary differs.
if mode == "cooling", name = "Q_Evap"; else, name = "Q_Chiller"; end
end

function value = localMeanTail(ts, windowSeconds)
assert(isa(ts, "timeseries"), "EVTM:MissingTimeseries", ...
    "Expected a logged timeseries output.");
t = double(ts.Time(:));
y = squeeze(double(ts.Data));
if ~isvector(y), y = y(:, 1); end
y = y(:);
mask = t >= max(t(end) - windowSeconds, t(1));
value = mean(y(mask), "omitnan");
end
