// GEOG 392 Group 10: a sandbox map of the pipeline zones and the spring imagery, in the Earth Engine Code Editor.
//
// 1. Open https://code.earthengine.google.com and pick the Cloud project research-476723 (top right).
// 2. Paste this whole script into a new script and press Run.
// 3. In the panel on the left, pick an ecoregion and two springs. Turn layers on and off in the Layers box (top right).
// 4. Click anywhere on the map: a chart shows that spot's spring NDVI (50 m circle), 2008-2026.
//
// Viewing uses a little of the project's monthly compute (online requests count); it starts no batch tasks, so it does
// not wait behind the statewide exports. While the project is in restricted mode (until the quota resets Nov 1),
// layers can be slow to draw. The project's zone layers need read access to research-476723's assets; the imagery and
// the click chart work for anyone.
//
// This is for looking, not for numbers: the analysis uses the exported composites (Landsat put on the Sentinel-2 scale
// with the project's own line, water masked with JRC and land cover). Here Landsat is only adjusted to OLI (Roy et al.
// 2016) and water is masked with each image's MNDWI.

// The Cloud project that holds the zone assets. To use your own, upload the zones (zones/ee_upload.py) and change this.
var PROJECT = 'research-476723';
var ROOT = 'projects/' + PROJECT + '/assets/geog392/';
var SPRING = ['-03-01', '-05-01'];                 // every spring is March 1 to May 1 (plan 5.2)
var CS_MIN = 0.6;                                   // Cloud Score+ cs_cdf kept at 0.6 or more
var SCENE_CLOUD_MAX = 60;                           // scenes over 60% cloud are skipped

// The 11 Texas ecoregions (EPA Level III) the statewide run is split into, and their asset folders.
var REGIONS = {
  '24 Chihuahuan Deserts': 'chihuahuan_deserts', '25 High Plains': 'high_plains',
  '26 Southwestern Tablelands': 'southwestern_tablelands', '27 Central Great Plains': 'central_great_plains',
  '29 Cross Timbers': 'cross_timbers', '30 Edwards Plateau': 'edwards_plateau',
  '31 Southern Texas Plains': 'southern_texas_plains', '32 Texas Blackland Prairies': 'texas_blackland_prairies',
  '33 East Central Texas Plains': 'east_central_texas_plains', '34 Western Gulf Coastal Plain': 'western_gulf_coastal_plain',
  '35 South Central Plains': 'south_central_plains'
};
var texas = ee.FeatureCollection('TIGER/2018/States').filter(ee.Filter.eq('NAME', 'Texas')).geometry();

// ---- Imagery ------------------------------------------------------------------------------------------------------

// Sentinel-2 (2018-2026): Cloud Score+ and scene classes 1 (saturated), 2 (dark) and 11 (snow), as in Part 2.
function s2Spring(region, year) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(region).filterDate(year + SPRING[0], year + SPRING[1])
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', SCENE_CLOUD_MAX))
    .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf'])
    .map(function (img) {
      var scl = img.select('SCL');
      var clear = img.select('cs_cdf').gte(CS_MIN).and(scl.neq(1)).and(scl.neq(2)).and(scl.neq(11));
      return img.select(['B2', 'B3', 'B4', 'B8', 'B11'], ['blue', 'green', 'red', 'nir', 'swir1'])
        .divide(10000).toFloat().updateMask(clear);
    });
}

// Landsat 5, 7, 8 and 9 (2008-2017 in the analysis): QA_PIXEL fill, cloud, cirrus, shadow, snow and water bits,
// saturation, and TM/ETM+ adjusted to OLI with Roy et al. (2016), as in extract/part2.py.
var QA_BAD = 191;                                   // 0b10111111
var ROY_SLOPE = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937];
var ROY_ICPT = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254];
var NAMES = ['blue', 'green', 'red', 'nir', 'swir1'];
function landsatPrep(oli) {
  return function (img) {
    var s = img.select(oli ? ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6'] : ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5'], NAMES)
      .multiply(0.0000275).add(-0.2);
    if (!oli) s = s.multiply(ee.Image.constant(ROY_SLOPE)).add(ee.Image.constant(ROY_ICPT)).rename(NAMES);
    var dry = s.normalizedDifference(['green', 'swir1']).lte(0);
    var ok = img.select('QA_PIXEL').bitwiseAnd(QA_BAD).eq(0).and(img.select('QA_RADSAT').eq(0)).and(dry);
    return s.toFloat().updateMask(ok);               // one band type, so TM/ETM+ and OLI images can be merged
  };
}
function landsatSpring(region, year) {
  function col(id, oli) {
    return ee.ImageCollection(id).filterBounds(region).filterDate(year + SPRING[0], year + SPRING[1])
      .filter(ee.Filter.lt('CLOUD_COVER', SCENE_CLOUD_MAX)).map(landsatPrep(oli));
  }
  return col('LANDSAT/LT05/C02/T1_L2', false).merge(col('LANDSAT/LE07/C02/T1_L2', false))
    .merge(col('LANDSAT/LC08/C02/T1_L2', true)).merge(col('LANDSAT/LC09/C02/T1_L2', true));
}

// One spring's median image: Sentinel-2 from 2018, Landsat before (the same split as the analysis). A spring with no
// usable scene gives a fully masked image (a gap on the map and in the chart) instead of an error.
var EMPTY = ee.Image.constant([0, 0, 0, 0, 0]).rename(NAMES).toFloat().updateMask(0);
function spring(region, year) {
  var col = year >= 2018 ? s2Spring(region, year) : landsatSpring(region, year);
  return ee.Image(ee.Algorithms.If(col.size().gt(0), col.median(), EMPTY));
}
function ndvi(img) { return img.normalizedDifference(['nir', 'red']).rename('NDVI'); }

// ---- The project's zones ------------------------------------------------------------------------------------------

// Each uploaded zone file is a folder of pieces (part_0000, part_0001, ...). Join the pieces into one collection.
// A folder that is empty (still uploading) or unreadable gives an empty collection and a note in the Console.
function zones(folder) {
  var parts = [];
  try {
    parts = (ee.data.listAssets(ROOT + folder).assets || []).map(function (a) { return ee.FeatureCollection(a.name); });
  } catch (e) {
    print('Cannot read ' + folder + ' (no access, or it does not exist yet).');
  }
  print(folder + ': ' + parts.length + ' pieces uploaded');
  return ee.FeatureCollection(parts).flatten();
}
function ring(fc, band) { return fc.filter(ee.Filter.stringEndsWith('zone_id', '_r' + band)); }

// Spill sites (the 50 m circle) and their comparison spots on the same line: the D30 set (spills_2010).
var spillZones = zones('spills_2010');
var spillSites = spillZones.filter(ee.Filter.or(ee.Filter.stringContains('zone_id', '_spill_r0-25'),
                                                ee.Filter.stringContains('zone_id', '_spill_r25-50')));
var spillSpots = spillZones.filter(ee.Filter.and(ee.Filter.stringContains('zone_id', '_spill_').not(),
                                                 ee.Filter.stringEndsWith('zone_id', '_r0-25')));

// Natural land on NLCD 2021 (D48): forest 41-43, shrub 52, grassland 71. Everything else is shown grey.
var nlcd = ee.Image('USGS/NLCD_RELEASES/2021_REL/NLCD/2021').select('landcover');
var natural = nlcd.remap([41, 42, 43, 52, 71], [1, 1, 1, 1, 1], 0).rename('natural');

// ---- Drawing ------------------------------------------------------------------------------------------------------

var GREEN = ['f7fcf5', 'c7e9c0', '74c476', '238b45', '00441b'];               // one hue, light to dark (NDVI)
var CHANGE = ['8c510a', 'd8b365', 'f6e8c3', 'f5f5f5', 'c7eae5', '5ab4ac', '01665e'];  // browner / greener, grey at 0

function draw(regionName, yearA, yearB) {
  Map.layers().reset();
  var code = regionName.split(' ')[0];
  var region = ee.FeatureCollection('EPA/Ecoregions/2013/L3').filter(ee.Filter.eq('us_l3code', code))
    .geometry().intersection(texas, 100);
  var a = spring(region, yearA).clip(region), b = spring(region, yearB).clip(region);
  var ndviA = ndvi(a), ndviB = ndvi(b);

  Map.addLayer(b, {bands: ['red', 'green', 'blue'], min: 0.02, max: 0.25}, 'Spring ' + yearB + ', true color', false);
  Map.addLayer(ndviA, {min: 0, max: 0.6, palette: GREEN}, 'Spring ' + yearA + ' NDVI', false);
  Map.addLayer(ndviB, {min: 0, max: 0.6, palette: GREEN}, 'Spring ' + yearB + ' NDVI');
  Map.addLayer(ndviB.subtract(ndviA), {min: -0.2, max: 0.2, palette: CHANGE},
               'NDVI change ' + yearA + ' to ' + yearB + ' (brown = less green)', false);
  Map.addLayer(natural.updateMask(natural.not()).clip(region), {palette: ['9e9e9e']},
               'Not natural land (NLCD 2021; dropped by D48)', false);
  Map.addLayer(ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(region)]), 1, 2), {palette: ['ffd400']},
               regionName);

  // The statewide zones of this ecoregion: v2 (measured) and v3 (the rerun; pieces appear as they upload).
  var v2 = zones('wall_' + code + '_' + REGIONS[regionName]);
  var v3 = zones('wall_v3_' + code + '_' + REGIONS[regionName]);
  Map.addLayer(ring(v2, '0-50').style({color: 'd7191c', fillColor: 'd7191c88', width: 0}), {}, 'v2: 0-50 m band');
  Map.addLayer(ring(v2, '500-1000').style({color: '2c7bb6', fillColor: '2c7bb644', width: 0}), {},
               'v2: comparison ring 500-1,000 m', false);
  Map.addLayer(ring(v3, '0-50').style({color: '7b3294', fillColor: '7b329488', width: 0}), {},
               'v3: 0-50 m band (uploaded so far)', false);
  Map.addLayer(spillSpots.style({color: '000000', fillColor: 'ffffff00', width: 1}), {}, 'Spill comparison spots', false);
  Map.addLayer(spillSites.style({color: 'ff00ff', fillColor: 'ff00ff66', width: 2}), {}, 'Spill sites (50 m circle)');

  if (regionName !== lastRegion) Map.centerObject(region, 8);      // keep the view when only the springs change
  lastRegion = regionName;
}
var lastRegion = null;

// ---- Click chart: one spot's spring NDVI, 2008-2026 -----------------------------------------------------------------

var chartPanel = ui.Panel({style: {width: '360px'}});
function chartAt(coords) {
  var pt = ee.Geometry.Point([coords.lon, coords.lat]);
  var circle = pt.buffer(50);
  var years = ee.List.sequence(2008, 2026).getInfo();
  var rows = ee.FeatureCollection(years.map(function (y) {
    var v = ndvi(spring(circle, y)).reduceRegion({reducer: ee.Reducer.median(), geometry: circle, scale: 10});
    return ee.Feature(null, {spring: y, NDVI: v.get('NDVI'), sensor: y >= 2018 ? 'Sentinel-2' : 'Landsat'});
  }));
  chartPanel.clear();
  chartPanel.add(ui.Label('Spring NDVI in a 50 m circle at ' + coords.lat.toFixed(5) + ', ' + coords.lon.toFixed(5)));
  chartPanel.add(ui.Chart.feature.byFeature(rows, 'spring', ['NDVI']).setChartType('LineChart').setOptions({
    hAxis: {title: 'Spring (Landsat to 2017, Sentinel-2 from 2018)', format: '####'},
    vAxis: {title: 'NDVI (median)'}, legend: {position: 'none'}, pointSize: 4, lineWidth: 2, colors: ['238b45']
  }));
  Map.addLayer(circle, {color: 'ffd400'}, 'Clicked spot');
}
Map.onClick(chartAt);
Map.style().set('cursor', 'crosshair');

// ---- Panel --------------------------------------------------------------------------------------------------------

var yearList = ee.List.sequence(2008, 2026).getInfo().map(function (y) { return String(y); });
var regionSel = ui.Select({items: Object.keys(REGIONS), value: '27 Central Great Plains'});
var yearASel = ui.Select({items: yearList, value: '2018'});
var yearBSel = ui.Select({items: yearList, value: '2026'});
function redraw() { draw(regionSel.getValue(), Number(yearASel.getValue()), Number(yearBSel.getValue())); }
regionSel.onChange(redraw); yearASel.onChange(redraw); yearBSel.onChange(redraw);

var panel = ui.Panel({style: {width: '380px'}});
panel.add(ui.Label('Pipelines from Space: sandbox map', {fontWeight: 'bold', fontSize: '16px'}));
panel.add(ui.Label('Pick an ecoregion and two springs (March 1 to May 1). Click the map for a spot\'s NDVI record.'));
panel.add(ui.Label('Ecoregion')); panel.add(regionSel);
panel.add(ui.Label('Earlier spring')); panel.add(yearASel);
panel.add(ui.Label('Later spring')); panel.add(yearBSel);
panel.add(ui.Label('For looking only: the reported numbers come from the exported composites.',
                   {fontSize: '11px', color: '666666'}));
panel.add(chartPanel);
ui.root.insert(0, panel);

Map.setOptions('HYBRID');
redraw();
