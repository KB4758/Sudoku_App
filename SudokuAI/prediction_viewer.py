"""Run python prediction_viewer.py in SudokuAI to open an offline replay."""
import argparse
import base64
import json
import sys
import webbrowser
from array import array
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent


def conflicts(board, position, digit):
    """Find matching neighbors on the board BEFORE placing this digit."""
    row, col = divmod(position, 9)
    return [
        i for i, value in enumerate(board)
        if value == digit and i != position and (
            i // 9 == row or i % 9 == col or
            (i // 27, i % 9 // 3) == (row // 3, col // 3)
        )
    ]


def pack(scores):
    # A compact array of nine float32 scores per remaining blank, in board order.
    data = array("f", scores.flatten().tolist())
    if sys.byteorder != "little":
        data.byteswap()
    return base64.b64encode(data.tobytes()).decode("ascii")


@torch.no_grad()
def replay(model, inputs, solutions, device):
    model.eval()
    boards = inputs.to(device=device, dtype=torch.long).clone()
    counts = (boards == 0).sum(dim=1)
    blanks = counts[0].item()
    if not blanks or not (counts == blanks).all().item():
        raise ValueError("Each puzzle must have the same positive number of blanks.")
    n = len(boards)
    rows = torch.arange(n, device=device)
    moves, scores = [], []
    for _ in range(blanks):
        # Same choice and tie-breaking as train.py's solve_step. Predictions
        # stay on the board even after an error, just as in validation.
        logits = model(boards)
        probs = logits.softmax(dim=-1)
        confidence = probs.amax(dim=-1).masked_fill(boards != 0, -1)
        positions = confidence.argmax(dim=1)
        predictions = logits[rows, positions].argmax(dim=1) + 1
        moves.append(torch.stack((positions, predictions), dim=1))
        scores.append(probs.float())
        boards[rows, positions] = predictions

    moves = torch.stack(moves, dim=1).cpu().tolist()
    scores = torch.stack(scores, dim=1).cpu()
    results = []
    # The solution is used only for labeling the finished replay.
    for i, (start, answer) in enumerate(zip(inputs.tolist(), solutions.tolist())):
        board = start.copy()
        steps = []
        first = None
        for turn, (pos, digit) in enumerate(moves[i]):
            hits = conflicts(board, pos, digit)
            if digit != answer[pos] and first is None:
                first = turn
            empty = [j for j, value in enumerate(board) if value == 0]
            steps.append([pos, digit, hits, pack(scores[i, turn, empty])])
            board[pos] = digit
        results.append(dict(start=start, answer=answer, steps=steps, first=first))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1, help="First validation puzzle (1-based)")
    parser.add_argument("--count", type=int, help="Puzzles to replay, up to 256")
    parser.add_argument("--device", choices=["cpu", "xpu", "cuda"])
    args = parser.parse_args()
    if args.start < 1 or (args.count is not None and not 1 <= args.count <= 256):
        parser.error("Use --start 1 or higher and --count 1 to 256.")
    path = ROOT / "checkpoint.pth"
    if not path.is_file():
        path = ROOT / "model.pth"
    if not path.is_file():
        parser.error("Put this script next to checkpoint.pth or model.pth and model.py.")

    from model import SudokuAI
    torch.set_num_threads(4)
    device = args.device or (
        "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
    )
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SudokuAI()
    model.load_state_dict(saved.get("model", saved))
    model.to(device)
    start = args.start - 1
    if saved.get("validation") is not None:
        source = "Validation"
        boards, answers = saved["validation"]
        if start >= len(boards):
            parser.error(f"Only {len(boards)} saved validation puzzles.")
        stop = start + (args.count or 256)
        boards, answers = boards[start:stop], answers[start:stop]
    else:
        if start:
            parser.error("--start requires a checkpoint with saved validation puzzles.")
        from environment import generate_puzzle
        source = "Generated"
        count = args.count or 8
        blanks = saved.get("blanks", 50)
        print(f"Generating {count} puzzles with {blanks} blanks...", flush=True)
        pairs = [generate_puzzle(blanks / 81) for _ in range(count)]
        boards, answers = [torch.tensor(items) for items in zip(*pairs)]

    print(f"{path.name} | {device} | {source} puzzles: {len(boards)}", flush=True)
    results = replay(model, boards, answers, device)
    failed = [p for p in results if p["first"] is not None]
    illegal = sum(bool(p["steps"][p["first"]][2]) for p in failed)
    print(f"Failed: {len(failed)}/{len(results)} | First mistake broke a rule: {illegal} "
          f"| Legal but wrong: {len(failed) - illegal}")
    meta = dict(source=source, start=args.start, iteration=saved.get("iteration"),
                device=device, name=path.name)
    output = ROOT / "sudoku_replay.html"
    output.write_text(render(meta, results), encoding="utf-8")
    print(f"Replay: {output}")
    webbrowser.open(output.as_uri())


def render(meta, results):
    data = json.dumps([meta, results], separators=(",", ":"), allow_nan=False)
    return HTML.replace("__DATA__", data.replace("<", r"\u003c"))


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sudoku · Prediction replay</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#f3f5fa;--muted:#a1a8b6;--blue:#81a5ff;--line:#323640;
--error:#ff9298;--good:#78ddb8;--panel:#191c22}
body{margin:0;background:#101115;color:var(--ink);font:14px/1.35 "Segoe UI",Arial,sans-serif;
font-variant-numeric:tabular-nums}
main{width:min(950px,94%);margin:auto;padding:clamp(14px,3.5vh,42px) 0}
header,.row,nav,.controls,.tools{display:flex;align-items:center;gap:10px}
header,.row,nav{justify-content:space-between}
header{padding-bottom:18px;border-bottom:1px solid var(--line);margin-bottom:18px}
h1{font-size:23px;letter-spacing:-.7px;margin:0}small,.muted{color:var(--muted);font-size:13px}
.logo{display:grid;grid-template-columns:repeat(3,9px);gap:3px;margin-right:4px}
.logo i{aspect-ratio:1;background:#577dea;border-radius:2px}.logo i:nth-child(2n){background:#2d3b62}
button,select{font:inherit;color:var(--ink);background:#22252d;border:1px solid #393e4a;
padding:9px 14px;border-radius:8px;cursor:pointer;font-weight:600}
button:disabled{opacity:.38;cursor:default}
button:enabled:hover,select:hover{background:#303642}
button:focus-visible,select:focus-visible{outline:2px solid var(--blue)}
#next{background:#3866dc;border-color:#4b7df8;color:white}#next:hover{background:#4675ee}
#mistake:enabled{color:var(--error)}
nav{margin-bottom:18px;flex-wrap:wrap}.tools{flex-wrap:wrap}
.layout{display:grid;grid-template-columns:minmax(0,1.38fr) minmax(305px,1fr);gap:26px;align-items:start}
#board{display:grid;grid-template-rows:repeat(9,1fr);grid-template-columns:repeat(9,1fr);background:#16181e;
aspect-ratio:1;border:2px solid #9399a5;width:100%;overflow:hidden}
.cell{display:grid;place-items:center;position:relative;border-radius:0;padding:0;
border:0;border-right:1px solid #393d46;border-bottom:1px solid #393d46;background:transparent;
font-size:clamp(17px,3.1vw,30px);font-weight:600;cursor:default;min-width:0;line-height:1}
.cell:nth-child(3n){border-right:2px solid #9399a5}
.cell:nth-child(9n){border-right:0}
.cell:nth-child(n+19):nth-child(-n+27),.cell:nth-child(n+46):nth-child(-n+54){border-bottom:2px solid #9399a5}
.cell:nth-child(n+73){border-bottom:0}
.cell.peer{background:#1e2330}.cell.played{color:var(--blue)}
.cell.wrong,.cell.hit{color:var(--error);background:#42252e}
.cell.blank,.cell.played{cursor:pointer}.cell.blank:hover,.cell.played:hover{box-shadow:inset 0 0 0 2px #91abf5}
.cell.choice{background:#7399ff;color:#0b1328}.cell.inspect{box-shadow:inset 0 0 0 3px #fff}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0;color:var(--muted);font-size:13px}
.legend span:before{content:"";display:inline-block;width:9px;height:9px;background:var(--c);margin-right:6px;border-radius:2px}
aside{background:var(--panel);padding:20px;border-radius:14px;border:1px solid var(--line)}
.label{color:var(--muted);font-weight:600;font-size:11px;letter-spacing:1.5px;text-transform:uppercase}
#headline{font-size:22px;font-weight:600;letter-spacing:-.4px;margin:6px 0}
#confidence{font-size:22px;font-weight:600;color:var(--blue)}
#detail{min-height:40px;font-size:14px;margin:4px 0 12px}
.good{color:var(--good)}.bad{color:var(--error)}
#bars{margin:9px 0 14px}
.bar{display:grid;grid-template-columns:18px 1fr 75px;align-items:center;gap:8px;height:31px;color:var(--muted)}
.bar b{font-size:16px}.bar span{text-align:right;font-size:13px}
.track{height:7px;border-radius:5px;background:#30343d;overflow:hidden}
.fill{background:#858e9f;height:100%;border-radius:5px}
.top{color:var(--blue);font-weight:600}.top .fill{background:#7099ff}
#stats{border-top:1px solid var(--line);padding-top:12px;line-height:1.6}
footer{margin-top:10px}.controls{margin:10px 0}
#slider{width:100%;accent-color:#7399ff;cursor:pointer;margin:0}
#step{min-width:117px;font-weight:600}
#back,#next{min-width:105px}#inspectReset{font-size:12px;padding:4px 8px}
[hidden]{display:none!important}
@media(min-width:761px) and (max-height:820px){
main{width:min(890px,94%,calc(100vh + 110px));padding-top:12px}
header{padding-bottom:10px;margin-bottom:10px}nav{margin-bottom:12px}
aside{padding:14px}.bar{height:26px}.legend{margin:8px 0}footer{margin-top:0}
}
@media(max-width:760px){main{max-width:540px}.layout{grid-template-columns:1fr;gap:14px}
header,nav,.controls{flex-wrap:wrap}header{gap:6px}#slider{order:3;margin:8px 0}
.cell{font-size:5.6vw}.tools{gap:6px}button,select{padding:8px 10px}#step{flex:1;min-width:95px}
.bar{height:24px}aside{padding:14px}h1{font-size:20px}.legend{gap:10px}}
</style>
</head>
<body><main>
<header>
<div class="row"><div class="logo" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<h1>Sudoku <span style="color:var(--blue)">/</span> Prediction replay</h1></div>
<small id="model"></small>
</header>
<nav>
<div class="tools"><select aria-label="Puzzle" id="puzzles"></select>
<button id="failed">Next failure</button></div>
<div class="tools"><button id="reset">Start over</button><button id="mistake">First mistake</button></div>
</nav>
<div class="layout">
<section>
<div id="board" aria-label="Sudoku board"></div>
<div class="legend"><span style="--c:white">Given</span><span style="--c:#81a5ff">AI move</span>
<span style="--c:#ff9298">Wrong</span><span style="--c:#7399ff;border-bottom:1px solid #7399ff">Next move</span></div>
<footer>
<div class="controls"><div id="step"></div><input type="range" aria-label="Moves played" id="slider" min="0" value="0">
<button id="back">← Back</button><button id="next">Next →</button></div>
<small>Use ← and → to step. Click an empty cell for its scores or a played digit to revisit its move.</small>
</footer>
</section>
<aside>
<div class="row"><span id="label" class="label"></span><button id="inspectReset" hidden>Show AI pick</button></div>
<div class="row"><div id="headline"></div><div id="confidence"></div></div>
<div id="detail"></div>
<div id="distribution">
<div class="row label"><span>Digit</span><span>Probability</span></div>
<div id="bars"></div></div>
<div id="stats" class="muted"></div>
</aside>
</div></main>
<script>
"use strict";
const [meta, games] = __DATA__;
const el = id => document.getElementById(id);
const row = i => Math.floor(i / 9), col = i => i % 9;
const box = i => Math.floor(row(i)/3)*3 + Math.floor(col(i)/3);
const coord = i => 'R'+(row(i)+1)+' C'+(col(i)+1);
const mistakes = games.filter(g=>g.first !== null);
const illegal = mistakes.filter(g=>g.steps[g.first][2].length).length;
const failures = games.map((g,i)=>g.first===null ? -1 : i).filter(i=>i>=0);
let index = failures[0] ?? 0, turn = 0, inspect = null;
el('model').textContent = [meta.name, meta.iteration ? 'Iteration '+meta.iteration.toLocaleString('en-US') : '',
    meta.device.toUpperCase()].filter(Boolean).join('   ·   ');
games.forEach((g,i)=>{
    const label = meta.source+' #'+(meta.start+i)+(g.first===null?'  ·  Solved':'  ·  Failed');
    el('puzzles').add(new Option(label, i));
});
el('stats').innerHTML = '<b>'+mistakes.length+' failed out of '+games.length+' in this batch</b><br>'+
    'First mistakes · '+illegal+' broke a rule · '+(mistakes.length-illegal)+' legal but wrong';
function percent(value){
    if(value===1) return '100%';
    if(value>0.99995) return '>99.99%';
    if(value>0 && value<0.0001) return '<0.01%';
    return (value*100).toFixed(2)+'%';
}
function go(t){
    turn = Math.max(0,Math.min(games[index].steps.length,t));
    inspect = null;
    draw();
}
function describe(pos,digit,hits,answer,first,other){
    const correct = digit===answer;
    const title = !other && turn===first ? 'First mistake' : correct ? 'Correct' : 'Wrong';
    const rules = [];
    if(hits.some(i=>row(i)===row(pos))) rules.push('row');
    if(hits.some(i=>col(i)===col(pos))) rules.push('column');
    if(hits.some(i=>box(i)===box(pos))) rules.push('box');
    let note = rules.length ? 'Duplicate in '+rules.join(' / ') : correct ? 'Matches solution' : 'Legal but wrong';
    el('detail').innerHTML = '<b class="'+(correct?'good':'bad')+'">'+title+'</b> · Answer '+answer+'<br>'+note;
}
function draw(){
    const g = games[index], steps = g.steps, done = turn===steps.length;
    const board = g.start.slice(), played = new Map();
    for(let i=0;i<turn;i++){
        const [p,d] = steps[i];
        board[p] = d;
        played.set(p,i);
    }
    el('puzzles').value = index;
    el('back').disabled = turn===0;
    el('reset').disabled = turn===0 && inspect===null;
    el('next').disabled = done;
    el('failed').disabled = failures.length===0 || (failures.length===1 && index===failures[0]);
    el('mistake').disabled = g.first===null;
    el('slider').max = steps.length;
    el('slider').value = turn;
    el('step').textContent = done ? 'Finished' : 'Move '+(turn+1)+' of '+steps.length;
    let pick = -1, focus = -1, hits = [], digit = 0;
    el('distribution').hidden = done;
    el('inspectReset').hidden = inspect===null;
    if(!done){
        const [p,d,conflicts,encoded] = steps[turn];
        pick = p;
        focus = inspect ?? pick;
        const offset = board.slice(0,focus).filter(v=>v===0).length * 9;
        const bytes = Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
        const values = new DataView(bytes.buffer);
        const probs = Array.from({length:9},(_,j)=>values.getFloat32((offset+j)*4,true));
        digit = focus===pick ? d : probs.indexOf(Math.max(...probs))+1;
        hits = focus===pick ? conflicts : board.flatMap((v,i)=>v===digit &&
            (row(i)===row(focus)||col(i)===col(focus)||box(i)===box(focus)) ? [i] : []);
        el('label').textContent = focus===pick ? 'AI prediction' : 'Inspecting cell';
        el('headline').textContent = coord(focus)+' → '+digit;
        el('confidence').textContent = percent(probs[digit-1]);
        describe(focus,digit,hits,g.answer[focus],g.first,focus!==pick);
        el('bars').innerHTML = probs.map((v,i)=>'<div class="bar '+(i+1===digit?'top':'')+'"><b>'+
            (i+1)+'</b><div class="track"><div class="fill" style="width:'+(100*v)+
            '%"></div></div><span>'+percent(v)+'</span></div>').join('');
    } else {
        const errors = board.filter((d,i)=>d!==g.answer[i]).length;
        el('label').textContent = 'Result';
        el('headline').textContent = errors ? 'Puzzle failed' : 'Puzzle solved';
        el('confidence').textContent = '';
        el('detail').textContent = errors ? errors+' wrong out of '+steps.length+' moves. First mistake on move '+(g.first+1)+'.' :
            'All '+steps.length+' predictions matched the solution.';
    }
    el('board').replaceChildren();
    board.forEach((value,i)=>{
        const cell = document.createElement('div');
        cell.className = 'cell';
        cell.title = coord(i);
        if(focus>=0 && (row(i)===row(focus)||col(i)===col(focus)||box(i)===box(focus))) cell.classList.add('peer');
        if(played.has(i)){
            cell.classList.add('played');
            if(value!==g.answer[i]) cell.classList.add('wrong');
            cell.onclick = ()=>go(played.get(i));
        }else if(!value){
            cell.classList.add('blank');
            cell.onclick = ()=>{ inspect = i===pick || i===inspect ? null : i; draw(); };
        }
        if(hits.includes(i)) cell.classList.add('hit');
        if(i===pick) cell.classList.add('choice');
        if(i===inspect) cell.classList.add('inspect');
        cell.textContent = value || (i===pick ? steps[turn][1] : '');
        el('board').appendChild(cell);
    });
}
el('next').onclick = ()=>go(turn+1);
el('back').onclick = ()=>go(turn-1);
el('slider').oninput = e=>go(+e.target.value);
el('puzzles').onchange = e=>{ index = +e.target.value; go(0); e.target.blur(); };
el('failed').onclick = ()=>{ index = failures.find(i=>i>index) ?? failures[0]; go(0); };
el('mistake').onclick = ()=>go(games[index].first);
el('reset').onclick = ()=>go(0);
el('inspectReset').onclick = ()=>go(turn);
document.addEventListener('keydown', e=>{
    if(e.target.tagName==='SELECT' || e.altKey || e.ctrlKey || e.metaKey) return;
    if(e.key==='ArrowLeft' || e.key==='ArrowRight'){
        e.preventDefault();
        go(turn+(e.key==='ArrowRight'?1:-1));
    }
});
draw();
</script></body></html>"""


if __name__ == "__main__":
    main()
