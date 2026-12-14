function [projectDir, runtimeDir] = evtm_setup()
%EVTM_SETUP Add this package to the MATLAB path and validate dependencies.
%   The Simulink cache is kept outside the repository. This also avoids a
%   Simscape cache read failure seen when the repository path contains
%   non-ASCII characters on Windows.

projectDir = fileparts(mfilename('fullpath'));
modelsDir = fullfile(projectDir, 'models');
scriptsDir = fullfile(projectDir, 'scripts');

requiredFiles = {
    fullfile('models', 'cooling.slx')
    fullfile('models', 'heating.slx')
    fullfile('models', 'vehicle_speed.mat')
    fullfile('models', 'thermal_params.m')
    fullfile('models', 'thermal_scenario.m')
    fullfile('scripts', 'run_cooling.m')
    fullfile('scripts', 'run_heating.m')
    fullfile('scripts', 'run_vehicle_table.m')
    fullfile('scripts', 'export_cop_maps.m')
    fullfile('scripts', 'verify_models.m')
    fullfile('inputs', 'vehicle_conditions_template.csv')
    'COP_agent_cooling.xlsx'
    'COP_agent_heating.xlsx'
    };

requiredPaths = cellfun(@(name) fullfile(projectDir, name), ...
    requiredFiles, 'UniformOutput', false);
isPresent = cellfun(@isfile, requiredPaths);
if any(~isPresent)
    error('EVTM:MissingFiles', ...
        'Missing required package files: %s', strjoin(requiredFiles(~isPresent), ', '));
end

requiredProducts = {'Simulink', 'Simscape', 'Simscape Fluids'};
installedProducts = {ver().Name};
isInstalled = ismember(requiredProducts, installedProducts);
if any(~isInstalled)
    error('EVTM:MissingProducts', ...
        'Missing required MathWorks products: %s', ...
        strjoin(requiredProducts(~isInstalled), ', '));
end

addpath(projectDir, modelsDir, scriptsDir, '-begin');

runtimeDir = fullfile(tempdir, 'vehicle_thermal_management', version('-release'));
cacheDir = fullfile(runtimeDir, 'cache');
codegenDir = fullfile(runtimeDir, 'codegen');
Simulink.fileGenControl('set', ...
    'CacheFolder', cacheDir, ...
    'CodeGenFolder', codegenDir, ...
    'createDir', true);

rehash;
fprintf('EV thermal-management package is ready: %s\n', projectDir);
fprintf('Simulink generated files: %s\n', runtimeDir);
end
