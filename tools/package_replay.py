"""Bundle the replay viewer and its recordings into one offline HTML file."""
import argparse
import base64
import gzip
import json
import math
from pathlib import Path
import re

repo = Path(__file__).resolve().parents[1]
assets = repo / 'data/replays'
modules = repo / 'js'
pages = repo / 'pages'
individual_name = 'airplane-3x3-102-individual.json'


def encoded(data):
    return base64.b64encode(data).decode('ascii')


def bundle(src):
    """Translate local ES imports to named modules resolved by an embedded import map."""
    imports = {}

    def module(path):
        def resolve(match):
            specifier = match[1].split('?')[0]
            child = (path.parent / specifier).resolve()
            key = 'replay/' + child.relative_to(modules).as_posix()
            if key not in imports:
                imports[key] = None
                imports[key] = 'data:text/javascript;base64,' + encoded(module(child).encode('utf-8'))
            return 'from ' + json.dumps(key)

        return re.sub(r"""\bfrom\s*["'](\.[^"']+\.js(?:\?[^"']+)?)["']""", resolve, path.read_text(encoding='utf-8'))

    entry = module(src)
    return entry, json.dumps({'imports': imports}, separators=(',', ':'))


def check_passengers(run, name, layout, count, cabin):
    """Check supplemental recordings against the selector that will load them."""
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    frames = run.get('frames')
    if (run.get('scene') != 'airplane' or run.get('layout') != layout
            or run.get('agent_count') != count or not run.get('complete')
            or not isinstance(frames, list) or not frames or frames[-1] != []
            or not isinstance(frames[0], list) or len(frames[0]) != count
            or any(not isinstance(run.get(key), list) or len(run[key]) != count
                   for key in ('profiles', 'events'))):
        raise ValueError(f'Expected a complete {layout} recording for {count} passengers: {name}')
    if cabin:
        if run.get('variant') != 'E' or not all(
                number(run.get(k)) and run[k] > 0 for k in ('frame_stride', 'timestep')):
            raise ValueError(f'Expected version E with a simulation clock: {name}')
        for event in run['events']:
            if not isinstance(event, dict) or not {'bagStart', 'bagEnd'} <= event.keys():
                raise ValueError(f'Missing luggage events: {name}')
            start, end = event['bagStart'], event['bagEnd']
            if start is None and end is None:
                continue
            if not (number(start) and number(end) and 0 <= start < end):
                raise ValueError(f'Invalid luggage times: {name}')


def recordings():
    catalog = (assets / 'manifest.json').read_bytes()
    # A/B and C/D share trajectories. Store each file once, and validate that
    # duplicate references point to the same version, layout and passenger count.
    files = {}
    for item in json.loads(catalog)['replays']:
        layout = item.get('layout', '3x3')
        count = item['count']
        sources = {'original': item['file']}
        if item['scene'] == 'airplane':
            if layout == '3x3' and count == 102:
                sources['individual'] = individual_name
            if 'cabin' in item:
                sources['cabin'] = item['cabin']
        for version, name in sources.items():
            if (not isinstance(name, str) or name == 'manifest.json'
                    or not re.fullmatch(r'[\w .()-]+\.json', name)):
                raise ValueError(f'Expected a recording filename in the manifest: {name}')
            spec = (version, item['scene'], layout, count)
            if files.setdefault(name, spec) != spec:
                raise ValueError(f'Conflicting replay entries for {name}')

    data = {'manifest.json': encoded(gzip.compress(catalog, compresslevel=6, mtime=0))}
    for name, (version, _, layout, count) in files.items():
        raw = (assets / name).read_bytes()
        if version != 'original':
            check_passengers(json.loads(raw), name, layout, count, version == 'cabin')
        data[name] = encoded(gzip.compress(raw, compresslevel=6, mtime=0))
    return json.dumps(data, separators=(',', ':'))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('output', type=Path, help='destination HTML file')
    target = args.parse_args().output
    if target.suffix.lower() != '.html':
        args.error('expected an .html destination')
    html = (pages / 'replay.html').read_text(encoding='utf-8')
    css = (pages / 'replay.css').read_text(encoding='utf-8')
    license_text = (modules / 'vendor/three/LICENSE').read_text(encoding='utf-8')
    entry, import_map = bundle(modules / 'replay.js')
    if '</script' in entry.lower() or '</style' in css.lower():
        raise ValueError('Unexpected script or style terminator')
    if not ('replay/cabin.js' in import_map and 'three.core.min.js' in import_map):
        raise ValueError('Missing renderer dependencies')
    html, css_count = re.subn(r'<link rel="stylesheet" href="replay\.css(?:\?[^"]+)?">', lambda _: '<style>\n'+css+'\n</style>', html)
    html, js_count = re.subn(r'<script type="module" src="\.\./js/replay\.js(?:\?[^"]+)?"></script>', '', html)
    if css_count != 1 or js_count != 1 or html.count('</body>') != 1:
        raise ValueError('Changed replay template, check asset links.')
    # Only the page module resolves this local fetch. The compressed recordings are
    # decoded as needed to avoid keeping every cabin and all frames in memory.
    player = f'''
<!-- Three.js
{license_text}-->
<script type="importmap">{import_map}</script>
<script type="module">
const offlineFiles = {recordings()};
async function fetch(request) {{
  const name = String(request).split(/[?#]/, 1)[0].split("/").at(-1);
  if (!Object.hasOwn(offlineFiles, name)) return new Response(null, {{status: 404}});
  const raw = atob(offlineFiles[name]);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream, {{headers: {{"Content-Type": "application/json"}}}});
}}
{entry}
</script>
'''
    target.write_text(html.replace('</body>', player + '</body>'), encoding='utf-8')
    print(f'{target}  {target.stat().st_size / 1024**2:.2f} MiB')


if __name__ == '__main__':
    main()
