function export_cop_maps(points, outputDir, options)
%EXPORT_COP_MAPS Export candidate lookup maps for review and Python checks.

arguments
    points table
    outputDir (1, 1) string
    options.WriteCsv (1, 1) logical = false
end

required = ["mode","ambient_temp_degC","heat_flow_W","COP"];
assert(all(ismember(required, string(points.Properties.VariableNames))), ...
    "EVTM:InvalidPointTable", "Point table does not match the interface contract.");
if ~isfolder(outputDir), mkdir(outputDir); end

for mode = ["cooling", "heating"]
    data = points(points.mode == mode, :);
    if isempty(data), continue; end
    temps = unique(data.ambient_temp_degC, "sorted");
    loads = unique(data.heat_flow_W, "sorted");
    map = nan(numel(temps), numel(loads));
    for k = 1:height(data)
        i = find(temps == data.ambient_temp_degC(k), 1);
        j = find(loads == data.heat_flow_W(k), 1);
        if isnan(map(i, j))
            map(i, j) = data.COP(k);
        else
            map(i, j) = mean([map(i, j), data.COP(k)], "omitnan");
        end
    end

    % Match the authoritative interface layout: A1 is empty, B1 onward is
    % signed heat flow, A2 downward is ambient temperature, and the body is
    % COP. Cooling heat flow is negative; heating heat flow is positive.
    cells = cell(numel(temps) + 1, numel(loads) + 1);
    cells(1, 1) = {[]};
    cells(1, 2:end) = num2cell(loads(:)');
    cells(2:end, 1) = num2cell(temps(:));
    cells(2:end, 2:end) = num2cell(map);
    baseName = "COP_candidate_" + mode;
    writecell(cells, fullfile(outputDir, baseName + ".xlsx"), Sheet="Sheet1");
    if options.WriteCsv
        writecell(cells, fullfile(outputDir, baseName + ".csv"));
    end
end
end
