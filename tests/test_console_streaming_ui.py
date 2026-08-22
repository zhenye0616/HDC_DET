import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "console" / "Drone Detection Console.dc.html"


class _VisibleCustomerTextParser(HTMLParser):
    """Collect only text and accessibility copy a browser can present."""

    def __init__(self):
        super().__init__()
        self._ignored_depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        starts_ignored_region = tag in {"script", "style"} or any(
            key == "data-technical-explainer" for key, _ in attrs
        )
        if self._ignored_depth:
            self._ignored_depth += 1
            return
        if starts_ignored_region:
            self._ignored_depth = 1
            return
        for key, value in attrs:
            if key in {"alt", "aria-label", "placeholder", "title"} and value:
                self.parts.append(value)

    def handle_endtag(self, tag):
        if self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data):
        if not self._ignored_depth:
            self.parts.append(data)


def _visible_customer_text(html):
    parser = _VisibleCustomerTextParser()
    parser.feed(html)
    without_bindings = re.sub(r"\{\{[\s\S]*?\}\}", " ", " ".join(parser.parts))
    return re.sub(r"\s+", " ", without_bindings).strip()


def _logic_source():
    html = CONSOLE.read_text()
    match = re.search(
        r'<script type="text/x-dc"[^>]*>([\s\S]*?)</script>', html
    )
    assert match, "console logic script is missing"
    return html, match.group(1)


def _run_node_logic(logic, body):
    script = (
        "const assert = require('node:assert/strict');\n"
        f"const LOGIC = {json.dumps(logic + chr(10) + 'return Component;')};\n"
        "class DCLogic {\n"
        "  constructor(props) { this.props = props || {}; this.state = {}; }\n"
        "  setState(update) {\n"
        "    const patch = typeof update === 'function' ? update(this.state) : update;\n"
        "    this.state = {...this.state, ...patch};\n"
        "  }\n"
        "}\n"
        "const Component = new Function('DCLogic', LOGIC)(DCLogic);\n"
        + body
    )
    result = subprocess.run(
        [shutil.which("node")],
        input=script,
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_live_view_uses_raw_frame_beneath_vector_overlays():
    html, _ = _logic_source()
    assert '<img src="{{ vmBgImg }}" alt="current source frame"' in html
    assert '<svg viewBox="{{ vmViewBox }}" preserveAspectRatio="none"' in html
    assert "j.raw_frame_urls || j.frame_urls" in html


def test_seed_mode_controls_are_explicit():
    html, logic = _logic_source()
    assert "TARGET PRESET" in html
    assert ">DRONE</button>" in html
    assert ">TANK</button>" in html
    assert "AUTO · PRESET" in html
    assert "MANUAL · BOX" in html
    assert "target_preset:'drone'" in logic
    assert "fd.append('target_preset', targetPreset)" in logic
    assert "SAMPLING FPS" in html
    assert 'disabled="{{ submitDisabled }}"' in html
    assert "seed_mode:'auto'" in logic
    assert "js.phase === 'propagating_auto'" in logic


def test_customer_surface_hides_internal_bank_and_model_vocabulary():
    html, _ = _logic_source()
    visible = _visible_customer_text(html)
    assert "VIDEO JOBS" in visible
    assert "DRONE" in visible
    assert "TANK" in visible

    forbidden = [
        r"\bmatched\s+memory\b",
        r"\breal[- ]harvest\b",
        r"\bOTSU\b",
        r"\bOWLv2\b",
        r"\bRFF\b",
        r"\bhyperdimensional\b",
        r"\bcos(?:ine)?\b",
        r"\bChamfer\b",
        r"\bRandom[- ]Fourier\b",
        r"\bOnlineHD\b",
        r"\bfp16\b",
        r"\bkernel\s+gamma\b",
        r"\bsegment(?:s|ed|ation)?\b",
        r"\bquality-gated\s+temporal\b",
        r"\bpooled\b",
    ]
    for pattern in forbidden:
        assert re.search(pattern, visible, re.IGNORECASE) is None, (
            f"customer-visible internal term matched {pattern!r}: {visible}"
        )


def test_requested_evidence_path_and_shape_diagnostic_are_present():
    html, logic = _logic_source()
    assert 'data-technical-explainer="evidence-path"' in html
    assert 'data-technical-explainer="shape-match"' in html
    assert "HDC SHAPE MATCH · INPUT vs REFERENCE" in html
    assert "DISPLAY DISTANCE" in html
    assert "DISPLAY SIMILARITY" in html
    assert "POINT MATCH" not in html
    assert "SAM2 TRACK CROP" in html
    assert "TRACK TIMELINE · SAM2 TRACK → HDC EVIDENCE → TEMPORAL CONFIRM" in html
    assert "DISPLAY ONLY" in html
    assert "never change the verdict" in html
    assert "['SEGMENT','SILHOUETTE','10,240-D HV','COSINE','BANK MATCH']" in logic
    assert "['◧','▣','⠿','≈','◎']" in logic
    assert 'IDENTIFICATION</div>' in html
    assert '{{ hdc.scoreLabel }}' in html
    assert "SAM2 MASK · TRACKED" in logic
    assert "TRACK MASK ON" in logic


def test_lean_memory_bank_second_tab_is_present_and_read_only():
    html, logic = _logic_source()
    assert '>VIDEO JOBS</button>' in html
    assert '>MEMORY BANK</button>' in html
    assert 'data-screen-label="Memory Bank"' in html
    assert "Reference libraries" in html
    assert "Read-only inventory" in html
    assert "SELECTED FOR NEXT RUN" in logic
    assert "/api/reference-libraries?limit=8" in logic
    assert "/api/banks/activate" not in logic


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_seed_mode_switch_controls_visibility_validation_and_payload():
    _, logic = _logic_source()
    harness = f"""
const assert = require('node:assert/strict');
(async () => {{
class DCLogic {{
  constructor(props) {{ this.props = props || {{}}; this.state = {{}}; }}
  setState(update) {{
    const patch = typeof update === 'function' ? update(this.state) : update;
    this.state = {{...this.state, ...patch}};
  }}
}}
class FakeFormData {{
  constructor() {{ this.entries = []; }}
  append(key, value) {{ this.entries.push([key, value]); }}
  get(key) {{ const row = this.entries.find(entry => entry[0] === key); return row && row[1]; }}
  has(key) {{ return this.entries.some(entry => entry[0] === key); }}
}}
global.FormData = FakeFormData;
const Component = new Function('DCLogic', {json.dumps(logic + chr(10) + 'return Component;')})(DCLogic);
const c = new Component({{apiBase:'http://unit', bufferFrames:3}});
c.state = {{...c.state, status:'live'}};
c._file = {{name:'clip.mp4'}};
c.refreshJobs = () => {{}};

assert.equal(c.state.form.seed_mode, 'auto');
assert.equal(c.state.form.target_preset, 'drone');
assert.equal(c.renderVals().formFields.some(field => field.key === 'seed_box'), false);
c.setTargetPreset('tank');
assert.equal(c.state.form.target_preset, 'tank');
assert.match(c.renderVals().targetPresetHelp, /armor targets/);
c.setState({{jobs:[{{job_id:'tankjob1', status:'queued', target_preset:'tank'}}]}});
assert.equal(c.renderVals().jobsView[0].source, 'TANK PRESET');
c.setState({{selJobId:'tankjob1', jobStatus:{{job_id:'tankjob1', status:'queued', target_preset:'tank'}}}});
assert.equal(c.renderVals().progPresetLabel, 'TANK PRESET');
c.setState({{jobStatus:{{job_id:'tankjob1', status:'running', phase:'selecting_seed', target_preset:'tank'}}}});
assert.match(c.renderVals().progHeadline, /Acquiring the tank/);
c.setState({{jobStatus:{{job_id:'dronejob', status:'running', phase:'selecting_seed', target_preset:'drone'}}}});
assert.match(c.renderVals().progHeadline, /Acquiring the drone/);
c.setSeedMode('manual');
c.setForm('seed_box', '445,165,531,235');
c.setForm('seed_frame', '7');
assert.equal(c.renderVals().formFields.some(field => field.key === 'seed_box'), true);
c.setSeedMode('auto');
assert.equal(c.renderVals().formFields.some(field => field.key === 'seed_box'), false);
assert.equal(c.state.form.seed_box, '445,165,531,235', 'manual values survive mode toggles');

const requests = [];
global.fetch = async (url, options) => {{
  requests.push({{url, options}});
  return {{ok:true, status:201, json:async()=>({{
    job_id:'job12345', status:'queued', target_preset:'tank',
    bank:{{id:'t72_v1', name:'T72 V1', total_views:2236, strict:0.70, loose:0.50,
      has_pose_sweep:true, path:'/private/reference/library', sha256:'secret',
      video_rule:{{threshold:0.58, min_hits:4, window_observations:7}}}}
  }})}};
}};
await c.submitJob();
let body = requests.at(-1).options.body;
assert.equal(body.get('target_preset'), 'tank');
assert.equal(body.get('seed_box'), 'auto');
assert.equal(body.has('seed_frame'), false, 'auto must ignore hidden manual values');
assert.equal(body.get('fps'), '6');
assert.deepEqual(c.state.jobStatus.bank, {{
  id:'t72_v1', name:'T72 V1', strict:0.70, loose:0.50,
  videoRule:{{threshold:0.58, min_hits:4, window_observations:7}},
  hasPoseSweep:true
}}, 'the selected job keeps only its safe run-scoped reference snapshot');
assert.equal('path' in c.state.jobStatus.bank, false);
assert.equal('sha256' in c.state.jobStatus.bank, false);

c.setSeedMode('manual');
c.setTargetPreset('drone');
c.setForm('seed_box', '1,2,3');
const beforeInvalid = requests.length;
await c.submitJob();
assert.equal(requests.length, beforeInvalid, 'invalid manual box must not submit');
assert.match(c.state.uploadErr, /four finite coordinates/);

c.setForm('seed_box', '445,165,531,235');
c.setForm('seed_frame', '7');
await c.submitJob();
body = requests.at(-1).options.body;
assert.equal(body.get('target_preset'), 'drone', 'manual mode still submits target provenance');
assert.equal(body.get('seed_box'), '445,165,531,235');
assert.equal(body.get('seed_frame'), '7');
assert.equal(body.get('fps'), '6');
}})().catch(error => {{ console.error(error); process.exitCode = 1; }});
"""
    result = subprocess.run(
        [shutil.which("node")],
        input=harness,
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_live_buffer_prebuffers_stalls_resumes_and_finalizes():
    _, logic = _logic_source()
    harness = f"""
const assert = require('node:assert/strict');
(async () => {{
class DCLogic {{
  constructor(props) {{ this.props = props || {{}}; this.state = {{}}; }}
  setState(update) {{
    const patch = typeof update === 'function' ? update(this.state) : update;
    this.state = {{...this.state, ...patch}};
  }}
}}
const Component = new Function('DCLogic', {json.dumps(logic + chr(10) + 'return Component;')})(DCLogic);
const response = payload => ({{ok:true, json:async()=>payload}});
const row = (index, verdict='REJECT') => ({{index, segments:[{{
  bbox:[1,2,3,4], score:0.2, verdict,
  polygon:[[1,2],[4,2],[4,6]], pose:[0,0,0]
}}]}});
const c = new Component({{apiBase:'http://unit', bufferFrames:3}});
c.state = {{...c.state, status:'live', tab:'video', selJobId:'job',
  jobStatus:{{job_id:'job', status:'running', target_preset:'tank'}},
  bank:{{strict:0.7, loose:0.6, videoRule:null, name:'Shahed-136'}}}};
let starts = 0;
c._startPlayback = delay => {{ starts += 1; c.state.playing = true; c.lastDelay = delay; }};
const header = {{width:32, height:24, sampling_fps:6, target_preset:'tank',
  model:{{name:'sam2_hiera_t', image_size:1024, mask_memory:3, memory_pe_policy:'tail'}}}};
let payloads = [
  {{status:'running', phase:'propagating', complete:false, offset:0, next_offset:2,
    total_frames:5, header, frames:[row(0),row(1)], raw_frame_urls:['/raw/0','/raw/1']}},
  {{status:'running', phase:'propagating', complete:false, offset:2, next_offset:3,
    total_frames:5, header, frames:[row(2)], raw_frame_urls:['/raw/2'], publish_fps:4.5}},
  {{status:'running', phase:'propagating', complete:false, offset:3, next_offset:4,
    total_frames:5, header, frames:[row(3)], raw_frame_urls:['/raw/3'], publish_fps:4.5}},
];
global.fetch = async () => response(payloads.shift());
await c.loadProgress('job');
assert.equal(c.state.run.frames.length, 2);
assert.equal(c.state.playing, false);
assert.equal(starts, 0);
await c.loadProgress('job');
assert.equal(c.state.run.frames.length, 3);
assert.equal(c.state.playing, true);
assert.equal(starts, 1);
assert.ok(c.buildLiveVM().sourceLabel.includes('TANK PRESET'));
c.setTargetPreset('drone');
assert.ok(c.buildLiveVM().sourceLabel.includes('TANK PRESET'),
  'run provenance must come from its header, not the next-job form');
c.state.frameIdx = 2;
c.advance();
assert.equal(c.state.frameIdx, 2, 'playback must stall at the live edge');
c.nextFrame();
assert.equal(c.state.frameIdx, 2, 'manual next must not wrap a live stream');
await c.loadProgress('job');
assert.equal(c.state.frameIdx, 3, 'a new delta resumes from the next frame');
assert.equal(c.state.run.urls[3], 'http://unit/raw/3');
const vm = c.buildLiveVM();
assert.equal(vm.bgImg, 'http://unit/raw/3');
assert.equal(vm.maskCount, 1);
assert.equal(vm.masks.length, 1, 'REJECT silhouettes remain visible as SAM overlays');

global.fetch = async () => response({{header, decision:{{confirmed:false}},
  frames:[row(0),row(1),row(2),row(3),row(4)],
  raw_frame_urls:['/raw/0','/raw/1','/raw/2','/raw/3','/raw/4']}});
c.setState({{showSamMask:false}});
await c.loadRun('job');
assert.equal(c.state.run.finalized, true);
assert.equal(c.state.run.complete, true);
assert.equal(c.state.frameIdx, 3, 'final handoff preserves the viewed frame');
assert.equal(c.state.playing, true, 'final handoff preserves playback');
assert.equal(c.state.showSamMask, false,
  'final handoff preserves the operator-selected hidden mask state');
assert.equal(c.state.run.urls[4], 'http://unit/raw/4');
}})().catch(error => {{ console.error(error); process.exitCode = 1; }});
"""
    result = subprocess.run(
        [shutil.which("node")],
        input=harness,
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_demo_barrel_annotation_is_narrow_honest_and_fail_closed():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(() => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const c = new Component({apiBase:'http://unit'});
const point = {name:'barrel_tip', part:'BARREL', label:'BARREL TIP',
  x:40, y:20, identified:true};
const lowPoint = {...point, name:'barrel_like_tip', part:'SHAPE',
  label:'BARREL-LIKE TIP', identified:false};
const segment = (verdict, part_points) => ({
  bbox:[10,10,40,20], polygon:[[10,10],[50,10],[50,30]],
  score: verdict === 'REJECT' ? 0.41 : 0.82, verdict, pose:[135,-20,0], part_points
});
const setFrame = (verdict, part_points) => {
  c.state = {...c.state, showSamMask:true, frameIdx:0,
    run:{id:'provenance', header:{width:100,height:50,target_preset:'tank'},
      decision:{}, finalized:true,
      frames:[{index:0,segments:[segment(verdict, part_points)]}], urls:['/raw/0']}};
};

setFrame('MATCH_LOOSE', {status:'placed', point_set:'barrel_tip', experimental:false,
  qualified:false, pose_source:'identity_first_hand', points:[point]});
let vm = c.buildLiveVM();
assert.equal(vm.points.length, 1);
assert.equal(vm.points[0].label, 'BARREL TIP');
assert.equal(vm.points[0].claim,
  'PROJECTED ANNOTATION · DEMO UNQUALIFIED · DISPLAY ONLY');
assert.equal(vm.pointsNote,
  'BARREL TIP · PROJECTED ANNOTATION · DEMO UNQUALIFIED · DISPLAY ONLY');
assert.equal(vm.pointsWithheld, false);
assert.deepEqual(c.state.run.frames[0].segments[0].pose, [135,-20,0],
  'overlay provenance must not replace the identity pose');

setFrame('MATCH_LOOSE', {status:'placed', point_set:'barrel_tip', experimental:false,
  qualified:true, pose_source:'identity_first_hand', points:[point]});
vm = c.buildLiveVM();
assert.equal(vm.points.length, 1,
  'release qualification metadata is not a visibility gate');
assert.equal(vm.points[0].claim,
  'PROJECTED ANNOTATION · DEMO UNQUALIFIED · DISPLAY ONLY',
  'the UI never upgrades the demo projection to a qualified claim');

setFrame('REJECT', {status:'placed', point_set:'barrel_tip', experimental:false,
  qualified:false, evidence:'low', pose_source:'identity_fallback', points:[lowPoint]});
vm = c.buildLiveVM();
assert.equal(vm.points[0].claim, 'LOW EVIDENCE · DISPLAY ONLY');
assert.equal(vm.points[0].label, 'BARREL-LIKE TIP');
assert.equal(vm.pointsNote, 'BARREL-LIKE TIP · LOW EVIDENCE · DISPLAY ONLY');

const unsupported = [
  {status:'placed', point_set:'legacy_multi', qualified:false, points:[point]},
  {status:'placed', point_set:'barrel_tip', experimental:true, qualified:false, points:[point]},
  {status:'placed', point_set:'barrel_tip', qualified:false,
    points:[point, {...point, name:'other_marker'}]},
  {status:'placed', point_set:'barrel_tip', qualified:false,
    points:[{...point, name:'other_marker'}]}
];
for (const payload of unsupported) {
  setFrame('MATCH_LOOSE', payload);
  vm = c.buildLiveVM();
  assert.equal(vm.points.length, 0);
  assert.equal(vm.pointsWithheld, true);
  assert.match(vm.pointsWithheldReason, /^UNSUPPORTED ANNOTATION/);
}

const withheld = [
  ['orientation_ambiguous', 'ORIENTATION AMBIGUITY'],
  ['no_first_hand_pose', 'NO FIRST-HAND POSE'],
  ['missing_pose_key', 'MISSING POSE KEY / TIP / ANNOTATION'],
  ['missing_barrel_tip', 'MISSING POSE KEY / TIP / ANNOTATION'],
  ['annotation_missing', 'MISSING POSE KEY / TIP / ANNOTATION'],
  ['refined_coordinates_unsupported', 'REFINED COORDINATES'],
  ['internal_error', 'INTERNAL ERROR'],
  ['PLACED', 'UNRECOGNIZED ANNOTATION STATUS'],
  ['orientation-ambiguous', 'UNRECOGNIZED ANNOTATION STATUS'],
  ['future_status', 'UNRECOGNIZED ANNOTATION STATUS']
];
for (const [status, reason] of withheld) {
  setFrame('MATCH_LOOSE', {status, pose_source:'none', points:[]});
  vm = c.buildLiveVM();
  assert.equal(vm.pointsWithheld, true, status);
  assert.equal(vm.pointsWithheldReason, reason, status);
  assert.equal(vm.pointsNote, '', status);
}

setFrame('MATCH_LOOSE', {status:'placed', point_set:'barrel_tip', qualified:false,
  pose_source:'identity_first_hand', points:[{...point, x:'40'}]});
vm = c.buildLiveVM();
assert.equal(vm.points.length, 0);
assert.equal(vm.pointsWithheldReason, 'MALFORMED ANNOTATION PAYLOAD');

setFrame('MATCH_LOOSE', {status:'placed', point_set:'barrel_tip', qualified:false,
  pose_source:'identity_first_hand', points:[point]});
c.toggleSamMask();
vm = c.buildLiveVM();
assert.equal(vm.points.length, 0, 'feature annotations continue to follow the mask toggle');
assert.equal(vm.pointsNote, '', 'the source note follows the hidden annotation layer');
assert.equal(vm.pointsWithheld, false);

setFrame('MATCH_LOOSE', {status:'orientation_ambiguous', pose_source:'none', points:[]});
assert.equal(c.renderVals().vmPointsWithheldReason, 'ORIENTATION AMBIGUITY');
})();
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_shape_diagnostic_projects_one_exact_frame_annotation_and_syncs_selection():
    html, logic = _logic_source()
    assert 'list="{{ hdc.pmPoints }}"' in html
    assert 'CLICK DOT TO OPEN EVIDENCE FRAME' in html
    assert 'ANNOTATION WITHHELD · {{ hdc.pmPointsNote }} · DISPLAY ONLY' in html
    _run_node_logic(
        logic,
        r"""
(() => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const c = new Component({apiBase:'http://unit'});
const demoPoint = {
  status:'placed', experimental:false, point_set:'barrel_tip', qualified:false,
  pose_source:'identity_first_hand', points:[
    {name:'barrel_tip', part:'BARREL', label:'BARREL TIP', x:12, y:12, identified:true}
  ]
};
const lowPoint = {...demoPoint, points:[
  {name:'barrel_like_tip', part:'SHAPE', label:'BARREL-LIKE TIP',
    x:12, y:12, identified:false}
]};
const segment = (score, verdict, part_points) => ({
  bbox:[10,10,40,20], polygon:[[10,10],[50,10],[50,30],[10,30]],
  score, verdict, pose:[135,-20,0], part_points
});
c.state = {showSamMask:true, frameIdx:1, selectedPoint:null,
  run:{id:'shape-match', header:{width:100,height:50,target_preset:'tank'},
    decision:{rule:{window_observations:2,threshold:.5}}, finalized:true,
    frames:[
      {index:0,segments:[segment(.89, 'MATCH_LOOSE', demoPoint)]},
      {index:1,segments:[segment(.61, 'MATCH_LOOSE', null)]}
    ], urls:['/raw/0','/raw/1']}};
let pm = c._buildShapeDiagnostic(c.state.run, 1, {loose:.5});
assert.equal(pm.pmFrameLabel, '01', 'the strongest exact runtime frame is used');
assert.equal(pm.pmPoints.length, 1);
assert.equal(pm.pmPoints[0].claim,
  'PROJECTED ANNOTATION · DEMO UNQUALIFIED · DISPLAY ONLY');
assert.equal(pm.pmPointsNote,
  'BARREL TIP · PROJECTED ANNOTATION · DEMO UNQUALIFIED · DISPLAY ONLY');
const samples = c._resampleClosed(c.state.run.frames[0].segments[0].polygon, 64);
const normalized = c._projectPointIntoNorm([12, 12], samples);
assert.equal(pm.pmPoints[0].x, (60 + normalized[0] * 26).toFixed(1),
  'frame-space x is projected with the exact contour normalization');
assert.equal(pm.pmPoints[0].y, (60 + normalized[1] * 26).toFixed(1),
  'frame-space y is projected with the exact contour normalization');
c.state = {...c.state, selectedPoint:'barrel_tip', selectedPointFrame:1};
pm = c._buildShapeDiagnostic(c.state.run, 1, {loose:.5});
assert.equal(pm.pmPoints[0].selected, false,
  'a same-name annotation on the current viewer frame cannot highlight another frame');
c.state = {...c.state, playing:true};
c._timer = setInterval(() => {}, 1000);
pm.pmPoints[0].onSelect();
assert.equal(c.state.selectedPoint, 'barrel_tip');
assert.equal(c.state.selectedPointFrame, 0);
assert.equal(c.state.frameIdx, 0, 'selecting a shape-card dot moves the viewer to its exact frame');
assert.equal(c.state.playing, false, 'shape-card annotation selection pauses playback');
const vm = c.buildLiveVM();
assert.equal(vm.points.find(p => p.name === 'barrel_tip').selected, true,
  'viewer and shape diagnostic share the selected annotation state');
c.selectPoint('barrel_tip');
assert.equal(c.buildLiveVM().points.find(p => p.name === 'barrel_tip').selected, false,
  'the main-view point click retains its existing same-frame toggle behavior');
c.selectPoint('barrel_tip');
assert.equal(c.buildLiveVM().points.find(p => p.name === 'barrel_tip').selected, true);

c.state = {...c.state, frameIdx:0, selectedPoint:null,
  run:{...c.state.run, frames:[{index:0,segments:[segment(.41, 'REJECT', lowPoint)]}], urls:['/raw/0']}};
const rejectedPm = c._buildShapeDiagnostic(c.state.run, 0, {loose:.5});
assert.equal(rejectedPm.pmPoints[0].claim, 'LOW EVIDENCE · DISPLAY ONLY');
assert.equal(rejectedPm.pmPointsNote,
  'BARREL-LIKE TIP · LOW EVIDENCE · DISPLAY ONLY');

c.state = {...c.state, frameIdx:0, selectedPoint:null, selectedPointFrame:null,
  run:{...c.state.run, frames:[{index:0,segments:[segment(.72, 'MATCH_STRICT',
    {status:'orientation_ambiguous', blocked:true, points:[]})]}], urls:['/raw/0']}};
const withheldPm = c._buildShapeDiagnostic(c.state.run, 0, {loose:.5});
assert.equal(withheldPm.pmPoints.length, 0);
assert.equal(withheldPm.pmPointsWithheld, true);
assert.equal(withheldPm.pmPointsNote, 'ORIENTATION AMBIGUITY',
  'an empty drive-frame overlay explains the runtime visibility gate');
})();
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_shape_annotation_selection_survives_a_decode_gated_seek():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
const images = [];
class FakeImage {
  set src(value) { this.url = value; images.push(this); }
  decode() { return Promise.resolve(); }
}
global.Image = FakeImage;
const c = new Component({apiBase:'http://unit'});
const segment = {bbox:[10,10,40,20], polygon:[[10,10],[50,10],[50,30],[10,30]],
  score:.82, verdict:'MATCH_LOOSE', pose:[0,0,0], part_points:{status:'placed',
  point_set:'barrel_tip', qualified:false, points:[
    {name:'barrel_tip', part:'BARREL', label:'BARREL TIP', x:12, y:12}
  ]}};
c.state = {...c.state, selJobId:'pending-point', frameIdx:1, playing:true,
  run:{id:'pending-point', header:{}, finalized:true, complete:true,
    frames:[{index:0,segments:[segment]},{index:1,segments:[segment]}],
    urls:['/raw/0','/raw/1']}};
c._timer = setInterval(() => {}, 1000);
c.selectPointAtFrame('barrel_tip', 0);
assert.equal(c.state.playing, false);
assert.equal(c.state.selectedPointFrame, 0);
assert.equal(c.state.frameIdx, 1, 'the seek waits for decode instead of changing frames early');
assert.equal(c._pendingFrame.index, 0);
images[0].onload();
await new Promise(resolve => setImmediate(resolve));
assert.equal(c.state.frameIdx, 0);
assert.equal(c.state.selectedPoint, 'barrel_tip');
assert.equal(c.state.selectedPointFrame, 0,
  'the point selection remains pinned when the pending seek resolves');
clearInterval(c._timer);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_raw_reject_stays_explicit_after_identity_latches():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(() => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const c = new Component({apiBase:'http://unit'});
const rejected = {bbox:[10,10,40,20], polygon:[[10,10],[50,10],[50,30]],
  score:0.20, verdict:'REJECT', pose:[135,-20,0], memory_index:4};
const bank = {id:'t72_v1', name:'T72 V1', strict:0.81, loose:0.71,
  has_pose_sweep:true, video_rule:{threshold:0.68,min_hits:1,window_observations:3}};
const latchedDecision = {confirmed:true, eligible:true, final:true,
  rule:{threshold:0.68,min_hits:1,window_observations:3},
  first_confirmation_window:{end_observation:0},
  hit_observation_indices:[0], usable_observation_indices:[0],
  track_confirmation:{confirmed:true,latched:true,currently_confirmed:true,
    confirmation_observation_index:0,required_consecutive_hits:1,
    tracked_observation_indices:[0],hit_observation_indices:[0],
    confirmed_observation_indices:[0]}};
const run = {id:'latched', header:{width:100,height:50,target_preset:'tank',bank},
  decision:latchedDecision, finalized:true, complete:true,
  frames:[{index:0,segments:[rejected]}], urls:['/raw/0']};
c.state = {...c.state, frameIdx:0, run};
let vm = c.buildLiveVM();
let hdc = c.buildHDC(vm);
assert.equal(vm.evidenceLabel, 'HDC REJECT 0.20 · REJECT');
assert.equal(vm.frameSummary, 'IDENTITY LATCHED · CURRENT RECHECK REJECT · HDC 0.200');
assert.match(vm.rail[0].title, /REJECT/);
assert.doesNotMatch(vm.rail[0].title, /\bLOW\b/);
assert.equal(hdc.has, true, 'latched identity keeps its orientation/reference card');
assert.equal(hdc.verdictLabel, 'REJECT · CURRENT RECHECK');
assert.equal(hdc.scoreLabel, 'RECHECK CONFIDENCE');
assert.equal(hdc.referenceLabel, 'REFERENCE 4 · DIAGNOSTIC');
assert.equal(hdc.hasDiagnosticNote, true);
assert.match(hdc.diagnosticNote, /not a current match/);
assert.equal(hdc.nodes.at(-1).label, 'BANK MATCH');
assert.equal(hdc.nodes.at(-1).iconColor, '#5C6878',
  'a current REJECT leaves the final bank-match node visibly unlit');
assert.equal(hdc.nodes.at(-2).connColor, 'rgba(146,165,189,.18)',
  'the diagnostic path stops before BANK MATCH');

c.state = {...c.state, run:{...run,
  decision:{confirmed:false,eligible:false,final:true},
  frames:[{index:0,segments:[rejected]}]}};
vm = c.buildLiveVM();
hdc = c.buildHDC(vm);
assert.equal(vm.evidenceLabel, 'HDC REJECT 0.20 · REJECT');
assert.equal(vm.frameSummary, 'SAM2 MASK · HDC REJECT · confidence 0.200');
assert.equal(hdc.reject, true);
assert.equal(hdc.verdictLabel, 'REJECT');
})();
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_same_track_latch_disappears_on_loss_and_resumes_on_reacquisition():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(() => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const c = new Component({apiBase:'http://unit'});
const matched = (score, verdict='MATCH_LOOSE') => ({bbox:[2,3,8,6],
  polygon:[[2,3],[10,3],[10,9]],score,verdict,pose:[0,0,0]});
const rule = {threshold:0.68,min_hits:2,window_observations:7};
const decision = {confirmed:false,eligible:false,final:true,rule,
  hit_observation_indices:[0,1],usable_observation_indices:[0,1,3],
  track_confirmation:{confirmed:true,latched:true,currently_confirmed:true,
    required_consecutive_hits:2,confirmation_observation_index:1,
    tracked_observation_indices:[0,1,3],hit_observation_indices:[0,1],
    confirmed_observation_indices:[1,3],
    post_confirmation_track_lost_indices:[2],
    post_confirmation_recheck_miss_indices:[3]}};
const run = {id:'resume',header:{width:16,height:12,target_preset:'tank',
    bank:{id:'t72_v1',name:'T72 V1',strict:.81,loose:.71,video_rule:rule}},
  decision,finalized:true,complete:true,urls:['/0','/1','/2','/3'],frames:[
    {index:0,segments:[matched(.8)]},
    {index:1,segments:[matched(.8)]},
    {index:2,segments:[]},
    {index:3,segments:[matched(.2,'REJECT')]}
  ]};
c.state = {...c.state,run,frameIdx:0};
let vm = c.buildLiveVM();
assert.equal(vm.confirmed,false);
assert.equal(vm.identityLatched,false);
assert.equal(vm.rail[0].confBg,'transparent');

c.setState({frameIdx:1});
vm = c.buildLiveVM();
assert.equal(vm.confirmed,true);
assert.equal(vm.identityLatched,true);
assert.equal(vm.rail[1].confirmStart,true);

c.setState({frameIdx:2});
vm = c.buildLiveVM();
assert.equal(vm.confirmed,false,'a missing SAM mask removes current confirmation');
assert.equal(vm.identityLatched,true,'identity remains latched through track loss');
assert.equal(vm.trackStateLabel,'CONFIRMED · TRACK LOST');
assert.equal(c.renderVals().tgtLabel,'TRACK LOST');
assert.equal(vm.rail[2].confBg,'transparent');

c.setState({frameIdx:3});
vm = c.buildLiveVM();
assert.equal(vm.confirmed,true,'the same SAM object resumes the latched identity');
assert.equal(vm.frameSummary,'IDENTITY LATCHED · CURRENT RECHECK REJECT · HDC 0.200');
assert.equal(c.renderVals().tgtLabel,'TARGET CONFIRMED');
assert.notEqual(vm.rail[3].confBg,'transparent');
})();
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_provisional_confirmation_is_monotonic_bounded_and_final_wins():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const response = payload => ({ok:true, json:async()=>payload});
const row = (index, score=0.80, verdict='MATCH_LOOSE') => ({index, segments:[{
  bbox:[1,2,8,8], polygon:[[1,2],[9,2],[9,10]], score, verdict,
  pose:[0,0,0], memory_index:1
}]});
const rule = {threshold:0.68, min_hits:4, window_observations:7};
const header = {width:32,height:24,sampling_fps:6,target_preset:'tank',
  bank:{id:'t72_v1',name:'T72 V1',strict:0.81,loose:0.71,
    has_pose_sweep:true,video_rule:rule}};
const provisional = (revision, confirmed, hits) => ({
  final:false, revision, as_of_observation:revision-1,
  confirmed, eligible:true, rule,
  hit_count:hits.length, hit_observation_indices:hits,
  usable_observation_indices:Array.from({length:revision},(_,i)=>i),
  first_confirmation_window:confirmed
    ? {start_observation:0,end_observation:6,hits:4} : null,
  track_confirmation:{confirmed:false,latched:false,currently_confirmed:false,
    required_consecutive_hits:4,confirmation_observation_index:null,
    tracked_observation_indices:Array.from({length:revision},(_,i)=>i),
    hit_observation_indices:hits,confirmed_observation_indices:[]}
});
const c = new Component({apiBase:'http://unit',bufferFrames:3});
c._startPlayback = () => { c.state.playing = true; };
c.state = {...c.state,status:'live',tab:'video',selJobId:'job',frameIdx:0,
  jobStatus:{job_id:'job',status:'running'}};
let payloads = [
  {status:'running',complete:false,offset:0,next_offset:5,header,
    frames:[0,1,2,3,4].map(i=>row(i)),
    raw_frame_urls:[0,1,2,3,4].map(i=>'/raw/'+i),
    provisional_decision:provisional(5,false,[0,1,4])},
  {status:'running',complete:false,offset:5,next_offset:6,header,
    frames:[row(5)],raw_frame_urls:['/raw/5'],
    provisional_decision:provisional(4,false,[0,1])},
  {status:'running',complete:false,offset:6,next_offset:7,header,
    frames:[row(6)],raw_frame_urls:['/raw/6'],
    provisional_decision:provisional(8,true,[0,1,4,6])},
  {status:'running',complete:false,offset:7,next_offset:7,header,
    frames:[],raw_frame_urls:[],
    provisional_decision:provisional(7,true,[0,1,4,6])}
];
global.fetch = async () => response(payloads.shift());
await c.loadProgress('job');
assert.equal(c.state.run.decision.revision,5);
assert.equal(c.state.run.decisionFinal,false);
assert.equal(c.renderVals().tgtLabel,'CONSECUTIVE SUPPORT 1/4');
await c.loadProgress('job');
assert.equal(c.state.run.decision.revision,5,'lower revision is rejected');
await c.loadProgress('job');
assert.equal(c.state.run.decision.revision,5,
  'a decision ahead of accumulated frames is rejected');
await c.loadProgress('job');
assert.equal(c.state.run.decision.revision,7);
assert.equal(c.renderVals().tgtLabel,'CONSECUTIVE SUPPORT 1/4',
  'non-consecutive clip support cannot create the live same-track latch');
let vm = c.buildLiveVM();
assert.equal(vm.confirmed,false,
  'clip qualification must not repaint an earlier playback frame');
assert.equal(vm.stamp,'');
assert.equal(vm.rail[5].confBg,'transparent');
assert.equal(vm.rail[6].confBg,'transparent');
c.setState({frameIdx:6});
vm = c.buildLiveVM();
assert.equal(vm.confirmed,false,
  'four non-consecutive hits never satisfy a four-consecutive latch');
assert.equal(vm.stamp,'');

payloads = [{status:'error',complete:true,offset:7,next_offset:7,header,
  frames:[],raw_frame_urls:[],error:'incomplete run',
  provisional_decision:provisional(7,true,[0,1,4,6])}];
await c.loadProgress('job');
assert.equal(c.state.run.decisionFinal,false);
assert.equal(c.renderVals().tgtLabel,'INCOMPLETE PREFIX · 1/4');
assert.match(c.renderVals().tgtSub,/no final clip verdict/);

const finalDecision = {
  ...provisional(7,true,[0,1,4,6]),final:true,verdict:'FINAL'
};
payloads = [{status:'done',complete:true,offset:7,next_offset:7,header,
  frames:[],raw_frame_urls:[],decision:finalDecision,
  provisional_decision:provisional(7,false,[0,1,4])}];
await c.loadProgress('job');
assert.equal(c.state.run.decisionFinal,true,
  'canonical decision outranks equal-revision provisional data');
assert.equal(c.state.run.decision.verdict,'FINAL');

const race = new Component({apiBase:'http://unit'});
race.state = {...race.state,status:'live',tab:'video',selJobId:'race',frameIdx:0,
  jobStatus:{job_id:'race',status:'running'},
  run:{id:'race',header,decision:provisional(1,false,[]),decisionFinal:false,
    frames:[row(0)],urls:['http://unit/raw/0'],complete:false,finalized:false}};
let resolveProgress;
global.fetch = url => url.includes('/progress?')
  ? new Promise(resolve => { resolveProgress = resolve; })
  : Promise.resolve(response({
      header,
      decision:{confirmed:false,eligible:true,rule,verdict:'CANONICAL'},
      frames:[row(0),row(1)],raw_frame_urls:['/raw/0','/raw/1']
    }));
const staleProgress = race.loadProgress('race');
await Promise.resolve();
await race.loadRun('race');
assert.equal(race.state.run.finalized,true);
resolveProgress(response({
  status:'running',complete:false,offset:1,next_offset:2,header,
  frames:[row(1)],raw_frame_urls:['/raw/1'],
  provisional_decision:provisional(2,false,[0])
}));
await staleProgress;
assert.equal(race.state.run.finalized,true,
  'stale same-job progress cannot demote a canonical run');
assert.equal(race.state.run.decision.verdict,'CANONICAL');
assert.equal(race.state.run.frames.length,2);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_submit_is_single_flight_stale_run_is_ignored_and_partial_error_is_visible():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
class FakeFormData {
  append() {}
}
global.FormData = FakeFormData;

const submit = new Component({apiBase:'http://unit'});
submit.state = {...submit.state, status:'live'};
submit._file = {name:'clip.mp4'};
submit.refreshJobs = () => {};
const applySubmitState = submit.setState.bind(submit);
let batchedSubmittingState = null;
submit.setState = update => {
  const patch = typeof update === 'function' ? update(submit.state) : update;
  if (patch && patch.submitting === true) { batchedSubmittingState = patch; return; }
  applySubmitState(patch);
};
let submitResolve;
let submitRequests = 0;
global.fetch = async () => {
  submitRequests += 1;
  return new Promise(resolve => { submitResolve = resolve; });
};
const first = submit.submitJob();
const second = submit.submitJob();
assert.equal(submitRequests, 1, 'submitting must guard a duplicate POST');
assert.equal(submit.state.submitting, false, 'the test simulates a batched React state update');
assert.equal(submit._submitInFlight, true, 'the instance latch closes the batching window');
applySubmitState(batchedSubmittingState);
assert.equal(submit.renderVals().submitDisabled, true);
submitResolve({ok:true, status:201, json:async()=>({job_id:'newjob', status:'queued'})});
await Promise.all([first, second]);
assert.equal(submit.state.selJobId, 'newjob');
assert.equal(submit.state.submitting, false);
assert.equal(submit._submitInFlight, false);

const limited = new Component({apiBase:'http://unit'});
limited.state = {...limited.state, status:'live', limits:{max_queued_jobs:7, max_retained_jobs:23}};
limited._file = {name:'clip.mp4'};
global.fetch = async () => ({ok:false, status:429});
await limited.submitJob();
assert.match(limited.state.uploadErr, /max 7 active/);
assert.equal(limited._submitInFlight, false, 'a rejected submit releases the instance latch');

const stale = new Component({apiBase:'http://unit'});
stale.state = {...stale.state, status:'live', selJobId:'A', run:null};
let runResolve;
global.fetch = async () => new Promise(resolve => { runResolve = resolve; });
const oldRequest = stale.loadRun('A', stale._selectionVersion());
stale._nextSelectionVersion();
stale.setState({selJobId:'B', run:null});
runResolve({ok:true, json:async()=>({header:{}, decision:{}, frames:[], raw_frame_urls:[]})});
await oldRequest;
assert.equal(stale.state.selJobId, 'B');
assert.equal(stale.state.run, null, 'an old run response must not overwrite the new selection');

const failed = new Component({apiBase:'http://unit'});
failed.state = {...failed.state, status:'live', tab:'video', selJobId:'errjob',
  jobStatus:{job_id:'errjob', status:'error', error:'predictor failed'},
  run:{id:'errjob', header:{width:32,height:24}, decision:null,
    frames:[{index:0,segments:[]}], urls:['/raw/0'], complete:true, finalized:false},
  frameIdx:0};
const values = failed.renderVals();
assert.equal(values.hasViewer, true);
assert.equal(values.showProgress, false);
assert.equal(values.showTerminalError, true, 'partial output must retain a visible terminal error');
assert.equal(values.terminalError, 'predictor failed');
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_terminal_error_fetches_last_delta_and_load_failure_clears_spinner():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
const row = index => ({index, segments:[{bbox:[1,2,3,4], score:0.2,
  verdict:'REJECT', polygon:[[1,2],[4,2],[4,6]], pose:[0,0,0]}]});
const terminal = new Component({apiBase:'http://unit'});
terminal.state = {...terminal.state, status:'live', tab:'video', selJobId:'errjob',
  jobStatus:{job_id:'errjob', status:'running', processed_frames:1}, frameIdx:0,
  run:{id:'errjob', header:{width:32,height:24}, decision:null,
    frames:[row(0)], urls:['http://unit/raw/0'], complete:false, finalized:false}};
terminal.refreshJobs = async () => {};
terminal._startPlayback = () => { terminal.state.playing = true; };
const requested = [];
global.fetch = async url => {
  requested.push(url);
  if (url.includes('/progress?')) return {ok:true, json:async()=>({
    status:'error', phase:'propagating', complete:true, offset:1, next_offset:2,
    total_frames:2, error:'late predictor failure', frames:[row(1)],
    raw_frame_urls:['/raw/1']
  })};
  return {ok:true, json:async()=>({job_id:'errjob', status:'error',
    processed_frames:2, total_frames:2, error:'late predictor failure'})};
};
await terminal.tick();
assert.equal(requested.some(url => url.includes('/progress?after=1')), true,
  'an error status with unpublished frames must fetch its terminal delta');
assert.equal(terminal.state.run.frames.length, 2);
assert.equal(terminal.state.jobStatus.status, 'error');
assert.equal(terminal.state.jobStatus.error, 'late predictor failure');
assert.equal(terminal.renderVals().showTerminalError, true);

const failedLoad = new Component({apiBase:'http://unit'});
failedLoad.state = {...failedLoad.state, status:'live', selJobId:'badjob', loadingRun:true};
global.fetch = async () => ({ok:false, status:500,
  json:async()=>({detail:'run artifact is corrupt'})});
await failedLoad.loadRun('badjob', failedLoad._selectionVersion());
assert.equal(failedLoad.state.loadingRun, false);
assert.match(failedLoad.state.uploadErr, /run artifact is corrupt/);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_thresholds_track_latch_and_historical_bank_snapshot():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const c = new Component({apiBase:'http://unit'});
c.refreshJobs = () => {};
c.refreshBanks = () => {};
c.refreshMemories = () => {};
global.fetch = async () => ({ok:true, json:async()=>({device:'mps',
  limits:{max_queued_jobs:7, max_retained_jobs:23}, bank:{
  id:'active', name:'Active bank', strict:0.70, loose:0.60,
  total_views:10, dim:10240, gamma:2, canon:64, has_pose_sweep:false,
  video_rule:{threshold:0.58, min_hits:4, window_observations:7}
}})});
await c.connect();
assert.equal(c.state.bank.loose, 0.60, 'HDC loose threshold must remain the bank threshold');
assert.equal(c.state.bank.videoRule.threshold, 0.58, 'temporal threshold is a separate rule');
assert.equal(c.state.limits.max_queued_jobs, 7);
c.setState({jobs:[{job_id:'one',status:'done'},{job_id:'two',status:'error'}]});
assert.equal(c.renderVals().jobsCountStr, '2 / 23');

const segment = {bbox:[1,2,5,6], polygon:[[1,2],[6,2],[6,8]], score:0.75,
  verdict:'MATCH_LOOSE', pose:[0,0,0]};
const snapshot = {id:'snapshot', name:'Snapshot target', strict:0.81, loose:0.71,
  has_pose_sweep:false, video_rule:{threshold:0.68, min_hits:1, window_observations:3}};
const nestedOnly = {confirmed:false, eligible:false, pooled_score:0.80,
  rule:{threshold:0.68, min_hits:1, window_observations:3},
  usable_observation_indices:[0],
  track_confirmation:{confirmed:true, latched:true, currently_confirmed:true,
    confirmation_observation_index:0, tracked_observation_indices:[0],
    hit_observation_indices:[0], confirmed_observation_indices:[0],
    required_consecutive_hits:1, threshold:0.68}};
c.state = {...c.state, selJobId:'oldjob', frameIdx:0,
  run:{id:'oldjob', header:{width:32,height:24,target_preset:'tank',bank:snapshot}, decision:nestedOnly,
    frames:[{index:0,segments:[segment]}], urls:['/raw/0'], complete:true, finalized:true}};
let vm = c.buildLiveVM();
assert.equal(vm.authoritativeConfirmed, false);
assert.equal(vm.confirmed, true,
  'the consecutive same-track latch owns live identity independently of clip qualification');
assert.equal(vm.stamp, 'ARMORED TARGET · CONFIRMED');
assert.equal(vm.rail[0].confirmStart, true);
assert.equal(c.renderVals().tgtLabel, 'TARGET CONFIRMED');

c.state = {...c.state, frameIdx:0, run:{...c.state.run,
  frames:[{index:0,segments:[segment]},{index:1,segments:[segment]}],
  urls:['/raw/0','/raw/1'],
  decision:{...nestedOnly, confirmed:true, eligible:true,
    first_confirmation_window:{start_observation:0,end_observation:1,hits:2},
    hit_observation_indices:[0,1],
    track_confirmation:{confirmed:false, currently_confirmed:false,
      tracked_observation_indices:[], confirmed_observation_indices:[],
      required_consecutive_hits:1, threshold:0.68}}}};
vm = c.buildLiveVM();
assert.equal(vm.authoritativeConfirmed, true);
assert.equal(vm.confirmed, false,
  'qualified non-latch clip support cannot create live identity');
assert.equal(vm.confirmationFrame, null);
assert.equal(vm.rail[0].confBg, 'transparent');
assert.notEqual(c.renderVals().tgtLabel, 'TARGET CONFIRMED');

c.setState({frameIdx:1});
vm = c.buildLiveVM();
assert.equal(vm.confirmed, false);
assert.equal(vm.trackAliveAtFrame, false);
assert.equal(vm.trackStateLabel, 'CONSECUTIVE SUPPORT 0/1');
assert.equal(c.renderVals().tgtLabel, 'IDENTIFIED',
  'top-level clip qualification remains separate from live identity');
assert.equal(vm.rail[1].confBg, 'transparent');
assert.equal(vm.stamp, '');
assert.equal(vm.bank.name, 'Snapshot target');
assert.equal(c.buildHDC(vm).typeLabel, 'Snapshot target',
  'the evidence header uses the immutable bank snapshot owned by the run');
assert.equal(c.renderVals().hdcLooseStr, '0.71');
assert.equal(c.renderVals().hdcStrictStr, '0.81');
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_run_snapshot_owns_reference_and_dynamic_copy_stays_customer_safe():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(() => {
global.React = {createElement:(type, props, ...children)=>({type, props:props||{}, children})};
const c = new Component({apiBase:'http://unit'});
const activeBank = {id:'shahed136', name:'Shahed-136', strict:0.70, loose:0.50,
  hasPoseSweep:true, path:'/private/active'};
const runBank = {id:'t72_v1', name:'T72 V1', total_views:2236,
  strict:0.81, loose:0.71, has_pose_sweep:true,
  path:'/private/historical', sha256:'do-not-expose',
  video_rule:{threshold:0.68, min_hits:1, window_observations:3,
    path:'/private/nested'}};
const segment = {bbox:[1,2,5,6], polygon:[[1,2],[6,2],[6,8]], score:0.83,
  verdict:'MATCH_STRICT', pose:[330,30,240], memory_index:42};
const decision = {confirmed:true, eligible:true,
  rule:{threshold:0.68, min_hits:1, window_observations:3},
  first_confirmation_window:{start_observation:0, end_observation:0, hits:1},
  usable_observation_indices:[0], hit_observation_indices:[0],
  track_confirmation:{tracked_observation_indices:[0]}};
const run = {id:'tankrun',
  header:{width:32, height:24, target_preset:'tank', bank:runBank},
  decision, frames:[{index:0, segments:[segment]}],
  urls:['http://unit/raw/0'], complete:true, finalized:true};
c.state = {...c.state, status:'live', bank:activeBank, selJobId:'tankrun', frameIdx:0,
  form:{...c.state.form, target_preset:'tank', seed_mode:'auto'},
  jobStatus:{job_id:'tankrun', status:'error', target_preset:'tank',
    error:'OWLv2 SAM2 OTSU cosine segment failure'},
  run};

const safeBank = c._sanitizeBankSnapshot(runBank);
assert.deepEqual(safeBank, {id:'t72_v1', name:'T72 V1',
  strict:0.81, loose:0.71,
  videoRule:{threshold:0.68, min_hits:1, window_observations:3},
  hasPoseSweep:true});
assert.equal('path' in safeBank, false);
assert.equal('sha256' in safeBank, false);
assert.equal('path' in safeBank.videoRule, false);

let vm = c.buildLiveVM();
let hdc = c.buildHDC({...vm, bank:activeBank});
assert.equal(vm.bank.id, 't72_v1',
  'the selected run snapshot wins even when the global active bank differs');
assert.equal(vm.bank.name, 'T72 V1');
assert.equal(hdc.typeLabel, 'T72 V1');
assert.equal(hdc.referenceLabel, 'REFERENCE 42');
assert.equal(hdc.matchedEl.props.src,
  'http://unit/api/bank/memories/42.png?bank=t72_v1',
  'memory_index resolves the exact run-scoped reference image');
assert.deepEqual(hdc.nodes.map(item => item.label),
  ['SEGMENT','SILHOUETTE','10,240-D HV','COSINE','BANK MATCH']);
assert.equal(hdc.verdictLabel, 'EVIDENCE · STRICT');
assert.equal(vm.silLabel, 'SAM2 MASK · TRACKED');
assert.equal(vm.evidenceLabel, 'HDC MATCH 0.83 · STRICT');

const values = c.renderVals();
assert.equal(values.seedModeHelp,
  'Searches the clip for a target using the selected preset.');
assert.equal(values.terminalError,
  'Processing stopped before the clip completed.');
const dynamicCopy = [
  values.targetPresetHelp, values.seedModeHelp, values.terminalError,
  values.progHeadline, values.progSub, values.progError,
  values.uploadErr, values.segStatus, values.tgtLabel, values.tgtSub,
  vm.evidenceLabel, vm.silLabel, vm.trackStateLabel, vm.frameSummary,
  vm.sourceLabel, vm.stamp, vm.railMeta.strictTag, vm.railMeta.ruleTag,
  ...vm.rail.map(item => item.title),
  hdc.typeLabel, hdc.verdictLabel, hdc.referenceLabel,
  hdc.rejTitle, hdc.rejNote
].filter(value => typeof value === 'string').join(' ');
const forbidden = /\b(?:otsu|owlv2|rff|hyperdimensional|cos(?:ine)?|chamfer|onlinehd|fp16|model|segment(?:ed|ation|s)?|pooled)\b|random[- ]fourier|kernel\s+gamma|quality-gated\s+temporal/i;
assert.equal(forbidden.test(dynamicCopy), false, dynamicCopy);

const legacySegment = {...segment};
delete legacySegment.memory_index;
c.state = {...c.state, run:{...run,
  frames:[{index:0, segments:[legacySegment]}]}};
vm = c.buildLiveVM();
hdc = c.buildHDC(vm);
assert.equal(hdc.referenceLabel, 'POSE REFERENCE');
assert.equal(hdc.matchedEl.props.src,
  'http://unit/api/bank/pose_thumb.png?yaw=330&pitch=30&roll=240&bank=t72_v1',
  'legacy references preserve all three recorded orientation axes without snapping');

const rejectedSegment = {...segment, verdict:'REJECT', score:0.20};
c.state = {...c.state, run:{...run,
  decision:{confirmed:false, eligible:false},
  frames:[{index:0, segments:[rejectedSegment]}]}};
vm = c.buildLiveVM();
hdc = c.buildHDC(vm);
assert.equal(hdc.reject, true);
assert.equal(forbidden.test([hdc.verdictLabel, hdc.rejTitle, hdc.rejNote].join(' ')), false);
})()
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_shape_diagnostic_uses_best_recent_hit_and_never_mutates_the_decision():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(() => {
const c = new Component({apiBase:'http://unit'});
const bank = {id:'t72_v1', name:'T72 V1', strict:0.81, loose:0.71,
  hasPoseSweep:true, videoRule:{threshold:0.68, min_hits:3, window_observations:7}};
const outline = [[0,0],[12,0],[12,8],[0,8]];
const segment = (score, verdict='MATCH_LOOSE', memory=1, polygon=outline) => ({
  bbox:[0,0,12,8], polygon:[[0,0],[3,0],[3,3]], comparison_polygon:polygon,
  score, verdict, pose:[135,-90,0], memory_index:memory
});
const frames = [
  {index:0,segments:[segment(0.99,'MATCH_STRICT',99)]},
  {index:1,segments:[]},
  {index:2,segments:[segment(0.80,'MATCH_LOOSE',12)]},
  {index:3,segments:[]},
  {index:4,segments:[]},
  {index:5,segments:[segment(0.86,'MATCH_STRICT',42)]},
  {index:6,segments:[segment(0.97,'MATCH_STRICT',77)]},
  {index:7,segments:[segment(0.82,'MATCH_LOOSE',7)]}
];
const decision = {confirmed:true,
  rule:{threshold:0.68,min_hits:3,window_observations:7},
  hit_observation_indices:[2,5,7]};
const run = {id:'tankrun', header:{bank}, decision, frames};
const reference = c._normPts(c._resampleClosed(outline, 64));
let requestedUrl = '';
c._bankContour = url => { requestedUrl = url; return reference; };
const before = JSON.stringify(decision);
const shapeDiagnostic = c._buildShapeDiagnostic(run, 7, c._runBank(run));

assert.equal(shapeDiagnostic.showPM, true);
assert.equal(shapeDiagnostic.pmFrameLabel, '06',
  'the strongest eligible hit in the trailing window is selected');
assert.equal(shapeDiagnostic.pmWindowLabel, 'BEST OF 7');
assert.equal(shapeDiagnostic.pmSourceLabel, 'HDC INPUT');
assert.equal(requestedUrl,
  'http://unit/api/bank/memories/42.png?bank=t72_v1');
assert.equal(shapeDiagnostic.pmDistStr, '0.000');
assert.equal(shapeDiagnostic.pmScoreStr, '1.000');
assert.match(shapeDiagnostic.pmPath, /^M /);
assert.match(shapeDiagnostic.pmNote, /not the HDC bank score/);
assert.equal(JSON.stringify(decision), before,
  'display-only matching must not alter confirmation or verdict evidence');

const fallbackSegment = segment(0.82, 'MATCH_LOOSE', 9);
fallbackSegment.comparison_polygon = [];
const fallbackRun = {id:'legacy', header:{bank},
  decision:{rule:decision.rule, hit_observation_indices:[0]},
  frames:[{index:0,segments:[fallbackSegment]}]};
c._bankContour = () => c._normPts(c._resampleClosed(fallbackSegment.polygon, 64));
assert.equal(c._buildShapeDiagnostic(fallbackRun, 0, c._runBank(fallbackRun)).showPM, true,
  'an empty optional comparison outline falls back to the display polygon');

const belowThreshold = segment(0.64, 'MATCH_LOOSE', 10);
const belowDecision = {rule:decision.rule, hit_observation_indices:[]};
const belowRun = {id:'below', header:{bank}, decision:belowDecision,
  frames:[{index:0,segments:[belowThreshold]},{index:1,segments:[]}]};
c._bankContour = () => reference;
const belowBefore = JSON.stringify(belowDecision);
const comparable = c._buildShapeDiagnostic(belowRun, 1, c._runBank(belowRun));
assert.equal(comparable.showPM, true);
assert.equal(comparable.pmFrameLabel, '01');
assert.equal(comparable.pmSourceLabel, 'HDC INPUT',
  'a below-decision-threshold match still provides display geometry');
assert.match(comparable.pmNote, /No HDC decision hit/);
assert.equal(JSON.stringify(belowDecision), belowBefore);

c.state = {...c.state, run:belowRun, frameIdx:1};
const pinned = c.buildHDC({confirmed:true});
assert.equal(pinned.none, true);
assert.equal(pinned.showPM, true,
  'the HDC shape card stays mounted when the current frame has no segment');
assert.equal(pinned.pmFrameLabel, '01');

const emptyRun = {id:'empty', header:{bank}, decision:{rule:decision.rule},
  frames:[{index:0,segments:[segment(0.4,'REJECT',3,[[0,0],[0,0],[0,0]])]}]};
const empty = c._buildShapeDiagnostic(emptyRun, 0, c._runBank(emptyRun));
assert.equal(empty.showPM, true);
assert.equal(empty.pmPath, '');
assert.equal(empty.pmSourceLabel, 'HDC INPUT');
})()
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_memory_bank_tab_loads_libraries_and_selects_next_run_preset():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
const bankDefault = new Component({apiBase:'http://unit', defaultTab:'bank'});
assert.equal(bankDefault.state.tab, 'bank');
const c = new Component({apiBase:'http://unit'});
global.fetch = async url => {
  assert.equal(url, 'http://unit/api/reference-libraries?limit=8');
  return {ok:true, json:async()=>({libraries:[
    {preset:'drone',id:'shahed136',name:'Shahed-136',memory_count:1968,
      samples:[{index:0,thumb:'/api/bank/memories/0.png?bank=shahed136'}]},
    {preset:'tank',id:'t72_v1',name:'T72 V1',memory_count:2236,samples:[]}
  ]})};
};
await c.refreshReferenceLibraries();
assert.equal(c.state.referenceLibraries.length, 2);
assert.equal(c.state.bankLoading, false);
let values = c.renderVals();
assert.equal(values.bankLibraries[0].name, 'Shahed-136');
assert.equal(values.bankLibraries[0].memoryCount, '1,968');
assert.equal(values.bankLibraries[0].samples[0].src,
  'http://unit/api/bank/memories/0.png?bank=shahed136');
assert.equal(values.bankLibraries[1].noSamples, true);
assert.equal(values.bankLibraries[1].statusLabel, 'READY');

c.state.referenceLibraries[1].memory_count = 0;
let unavailable = c.renderVals().bankLibraries[1];
assert.equal(unavailable.statusLabel, 'UNAVAILABLE');
assert.equal(unavailable.disabled, true);
unavailable.onUse();
assert.equal(c.state.form.target_preset, 'drone');
c.state.referenceLibraries[1].memory_count = 2236;

let refreshCalls = 0;
c.refreshReferenceLibraries = () => { refreshCalls += 1; };
c.state = {...c.state, playing:true};
c.goBank();
assert.equal(c.state.tab, 'bank');
assert.equal(c.state.playing, false);
assert.equal(refreshCalls, 1);
values = c.renderVals();
values.bankLibraries[1].onUse();
assert.equal(c.state.form.target_preset, 'tank');
assert.equal(c.state.tab, 'video');
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is unavailable")
def test_browser_buffer_waits_for_decode_and_never_advances_to_unready_frame():
    _, logic = _logic_source()
    _run_node_logic(
        logic,
        r"""
(async () => {
const images = [];
class FakeImage {
  set src(value) { this.url = value; images.push(this); }
  get src() { return this.url; }
  decode() { return new Promise(resolve => { this.resolveDecode = resolve; }); }
}
global.Image = FakeImage;
const c = new Component({apiBase:'http://unit', bufferFrames:3});
c.state = {...c.state, status:'live', tab:'video', selJobId:'job',
  jobStatus:{job_id:'job', status:'running'}};
let starts = 0;
c._startPlayback = () => { starts += 1; c.state.playing = true; };
const row = index => ({index, segments:[]});
global.fetch = async () => ({ok:true, json:async()=>({status:'running', complete:false,
  offset:0, next_offset:4, total_frames:6,
  header:{width:32,height:24,sampling_fps:6,playback_buffer_frames:3},
  frames:[row(0),row(1),row(2),row(3)],
  raw_frame_urls:['/raw/0','/raw/1','/raw/2','/raw/3']})});
await c.loadProgress('job');
assert.equal(images.length, 4);
assert.equal(starts, 0, 'published URLs are not a decoded browser buffer');

async function makeReady(image) {
  image.onload();
  image.resolveDecode();
  await new Promise(resolve => setImmediate(resolve));
}
await makeReady(images[0]);
await makeReady(images[1]);
assert.equal(starts, 0);
await makeReady(images[2]);
assert.equal(c._readyAhead(c.state.run, 0), 3);
assert.equal(starts, 1, 'autoplay starts only after three contiguous decoded images');

c.state.frameIdx = 2;
c.advance();
assert.equal(c.state.frameIdx, 2, 'playback cannot enter an undecoded frame');
await makeReady(images[3]);
c.advance();
assert.equal(c.state.frameIdx, 3);

const retry = new Component({apiBase:'http://unit', bufferFrames:1});
retry.state = {...retry.state, selJobId:'retry', frameIdx:0,
  run:{id:'retry', header:{}, frames:[row(0)], urls:['http://unit/raw/retry'],
    complete:true, finalized:true}};
retry._preloadFrame(retry.state.run, 0, retry._selectionVersion());
const firstRetry = images.at(-1);
firstRetry.onerror();
await new Promise(resolve => setTimeout(resolve, 70));
const secondRetry = images.at(-1);
assert.notEqual(secondRetry, firstRetry, 'a transient image failure must be retried');
assert.match(secondRetry.src, /hdc_retry=2/, 'retry bypasses a potentially cached failed response');
await makeReady(secondRetry);
assert.equal(retry._isFrameReady(retry.state.run, 0), true,
  'advance remains decode-gated and the retried frame becomes reachable only after decode');

const doomed = new Component({apiBase:'http://unit', bufferFrames:1});
doomed.state = {...doomed.state, selJobId:'doomed', frameIdx:0,
  run:{id:'doomed', header:{}, frames:[row(0)], urls:['http://unit/raw/doomed'],
    complete:true, finalized:true}};
const beforeDoomed = images.length;
doomed._preloadFrame(doomed.state.run, 0, doomed._selectionVersion());
images.at(-1).onerror();
await new Promise(resolve => setTimeout(resolve, 70));
images.at(-1).onerror();
await new Promise(resolve => setTimeout(resolve, 120));
images.at(-1).onerror();
await new Promise(resolve => setTimeout(resolve, 70));
assert.equal(images.length - beforeDoomed, 3, 'image retries are bounded to three attempts');
doomed._preloadFrame(doomed.state.run, 0, doomed._selectionVersion());
assert.equal(images.length - beforeDoomed, 3);
assert.equal(doomed._isFrameReady(doomed.state.run, 0), false);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )
