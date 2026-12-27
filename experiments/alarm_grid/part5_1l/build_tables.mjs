/**
 * Export the paired PAD sweep with the exploratory Part-5f + Off-1L group.
 * Matches the frozen ../build_tables.mjs layout without editing its protocol.
 * node build_tables.mjs [recognition_rounds.csv] [output.xlsx] [proof-directory]
 * Defaults to this experiment's archived CSV and results directory.
 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';

const here = dirname(fileURLToPath(import.meta.url));
const source = resolve(process.argv[2] || join(here, 'results/recognition_rounds.csv'));
const dest = resolve(process.argv[3] || join(here, 'results/报警档位对照_含连续缺失1L.xlsx'));
const proof = process.argv[4] ? resolve(process.argv[4]) :
    await fs.mkdtemp(join(tmpdir(), 'atsr-alarm-tables-'));
const deps = process.env.CODEX_DEPS || join(homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies');
const tools = process.env.SHEET_TOOLS || join(homedir(), '.codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1130.10127/skills/spreadsheets/container_tools');
const py = join(deps,'python/bin/python3');
const run = (script,args) => execFileSync(py,[join(tools,script+'.py'), ...args],{stdio:'inherit'});
await fs.mkdir(proof,{recursive:true});
await fs.mkdir(dirname(dest),{recursive:true});
const local = await fs.mkdtemp(join(proof,'runtime-'));
await fs.symlink(join(deps,'node/node_modules'),join(local,'node_modules'),'dir');
const resolveModule = createRequire(join(local,'export.mjs')).resolve;
const {Workbook,SpreadsheetFile} = await import(resolveModule('@oai/artifact-tool'));

const plan = JSON.parse(await fs.readFile(join(here, 'plan.json'), 'utf8'));
const archive = join(here, '../results');
const digest = b => createHash('sha256').update(b).digest('hex');
async function pinned(name, pin) {
  const src = await fs.readFile(join(archive,name));
  assert.equal(digest(src),pin,'Original archive changed: '+name);
  return src;
}
const delivery = JSON.parse(await pinned('delivery.json',plan.delivery));
const selection = JSON.parse(await pinned('selection.json',plan.selection));
assert.equal(selection.selected_bp,150);
assert.equal(plan.split,'test');
assert.equal(plan.rerank,false);
const levels = plan.levels_bp, part = plan.condition;
assert.deepEqual(levels,[10,20,35,50,60,70,80,90,100,150,200]);
assert.deepEqual(plan.draws,[1,2,3]);
assert.equal(part,'P5-1L');
assert.equal(plan.display,'Part-5f + Off-1L');
const codes = {
  C0:'Clean', C1:'Rand', C2:'Part-5f', C3:'Off-1L', C4:'Off-2L',
  C5:'Rand + Off-2L', C6:'Part-5f + Off-2L', C7:'Rand + Off-1L',
  C13:'Off-2L(U)', C14:'Part-20f', [part]:plan.display,
};
const full='AT-SR', naive='Naive-Rep', un='Unrepaired';
const repairs = [un,'Miss-Only',naive,full];
const aGroups = {
  C0:['Clean-Ref',naive,full], C1:[un,'Mask-Only',full], C2:[un,'Mask-Only',full],
  C3:[un,naive,full], C4:[un,naive,full], C7:repairs,
  C5:repairs, [part]:repairs, C6:repairs, C13:[un,full],
};
const composite = ['w/o ITRC','w/o SCG','w/o OFMR',full];
const bGroups = {
  C3:['w/o SCG',full], C4:['w/o SCG',full], C7:composite, C5:composite,
  [part]:composite, C6:composite, C14:['w/o RMFM',full],
};
const cGroups = Object.keys(aGroups).filter(c=>aGroups[c].includes(naive));
assert.deepEqual([...new Set([...repairs,...composite])].sort(),[...plan.methods].sort());
const extended = new Set(['C3/Naive-Rep','C4/Naive-Rep','C7/Naive-Rep',
    'C3/w/o SCG','C7/w/o ITRC','C7/w/o SCG','C7/w/o OFMR']);
const rounds = c => c==='C0' ? [0] : [1,2,3];
const rowKey = (c,m,bp) => [c,m,bp].join('|');
const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const names = ['A 方法对比','B 模块消融','C 朴素修复差值','逐轮记录'];
const first=8, n=plan.clips, partCount=plan.methods.length*plan.draws.length;
assert.equal(n,1337);
assert.equal(delivery.versions,1320);
assert.equal(partCount,21);
const file = await fs.readFile(source);
const sha = digest(file);
async function parse(src) {
  const csv = await Workbook.fromCSV(src.toString('utf8').replace(/^\uFEFF/,''),{sheetName:'Rows'});
  const [head,...rows] = csv.worksheets.getItemAt(0).getUsedRange().values;
  assert.deepEqual(head,['bp','condition','draw','method','correct','n','source']);
  return rows;
}
const data = await parse(file);
const original = await parse(await pinned('recognition_rounds.csv',delivery.files['recognition_rounds.csv']));
assert.equal(original.length,delivery.versions);
const ordered = rows => rows.map(r=>JSON.stringify(r)).sort();
assert.deepEqual(ordered(data.filter(r=>r[1]!==part)),ordered(original),'Mismatch in prior 1,320 versions');
const perArm = delivery.versions/levels.length + partCount;
assert.equal(data.length,perArm*levels.length, 'Unexpected number of recognition versions');
const unique = new Map();
function count(x) {
  assert.match(String(x),/^\d+$/);
  return Number(x);
}
for (const [bp,c,d,m,correct,total,origin] of data) {
  const arm=count(bp), draw=count(d), hits=count(correct);
  assert(levels.includes(arm) && codes[c] && rounds(c).includes(draw));
  assert.equal(count(total),n);
  assert(hits>=0 && hits<=n);
  assert.equal(origin,c===part?'part5_1l':extended.has(c+'/'+m)?'supplement':'Formal');
  const id = rowKey(c,m,arm)+'|'+draw;
  assert(!unique.has(id),'Repeated version '+id);
  unique.set(id,[arm,c,draw,m,hits,n,origin]);
}
const raw=[],groups=new Map();
for (const bp of levels) {
  for (const grouping of [aGroups,bGroups]) {
    for (const [c,methods] of Object.entries(grouping)) {
      for (const m of methods) {
        const key=rowKey(c,m,bp);
        if (groups.has(key)) continue;
        const rows=rounds(c).map(d=>unique.get(key+'|'+d));
        assert(rows.every(Boolean),'Missing recognition version '+key);
        const offset=raw.length+first;
        raw.push(...rows);
        groups.set(key,{offset,end:raw.length+first-1,size:rows.length,
          hits:rows.reduce((a,x)=>a+x[4],0)});
      }
    }
  }
}
assert.equal(raw.length,unique.size);
assert.equal(raw.filter(r=>r[6]==='supplement').length,delivery.extra);
assert.equal(raw.filter(r=>r[6]==='part5_1l').length,levels.length*partCount);
for (const method of [un,'Miss-Only']) {
  for (const d of plan.draws) {
    const fixed = new Set(levels.map(k=>unique.get(rowKey(part,method,k)+'|'+d)[4]));
    assert.equal(fixed.size,1,'Unexpected dependence on PAD level: '+method);
  }
}

const wb=Workbook.create();
const [A,B,C,R]=names.map(x=>wb.worksheets.add(x));
const color={ink:'#233B50',muted:'#445F72',accent:'#336B87',gray:'#F2F2F2',
  blue:'#E2EFFD',green:'#DDF2E5',base:'#245795',selected:'#14614A',line:'#CADBE4',
  gain:'#056751',loss:'#AE392F',neutral:'#53687C',dark:'#172D41',tint:'#F4F8FB'};
const single=(s,ref,value)=>{s.getRange(ref).values=[[value]];};
const font=(r,style={})=>{r.format.font={name:'Helvetica Neue',size:10,color:color.ink,...style};};
const rule=(r,side,fill=color.line)=>{r.format.borders={[side]:{style:'thin',color:fill}};};
const headings=[], links=[], check=[];
function frame(s,title,last,stop,freeze,notes) {
  s.showGridLines=false;
  const area=s.getRange('B2:'+last+stop);
  font(area);
  area.format.rowHeight=14;
  area.format.verticalAlignment='center';
  area.format.horizontalAlignment='left';
  s.getRange('A1:A'+stop).format.columnWidth=2.83203125;
  s.getRange('B2:B2').format.rowHeight=23;
  s.getRange('B4').format.rowHeight=6;
  single(s,'B2',basename(source).startsWith('demo_')?'【合成试排】'+title:title);
  single(s,'B3',s.name);
  font(s.getRange('B2'),{bold:true,size:14});
  font(s.getRange('B3'),{bold:true,color:color.accent});
  rule(s.getRange('B2:'+last+'2'),'bottom');
  for (let i=0;i<notes.length;i++){
    single(s,'B'+(5+i),notes[i]);
    font(s.getRange('B'+(5+i)),{italic:true,color:color.muted});
  }
  single(s,'A7','x');
  font(s.getRange('A7'),{color:'#BBCED8'});
  const h=s.getRange('B7:'+last+'7');
  h.format.horizontalAlignment='center';
  h.format.fill=color.gray;
  font(h,{bold:true});
  h.format.borders={top:{style:'thin',color:color.accent},bottom:{style:'thin',color:color.accent}};
  rule(s.getRange('B'+stop+':'+last+stop),'bottom',color.accent);
  s.freezePanes.freezeRows(7);
  s.freezePanes.freezeColumns(freeze);
  headings.push([s.name,last,stop,freeze]);
}
const endRaw=first+raw.length-1;
frame(R,'Volleyball 测试集逐轮判对数','H',endRaw,4,[
    '数据来自 '+basename(source)+'。100 bp 等于 1%。Clean 仅测一次，轮次记为 0。',
    'Formal 为原矩阵，supplement 为追加对照，part5_1l 为 Part-5f + Off-1L 探索性补测。',
]);
for (const [i,w] of [21,15,12,24,16,16,25].entries()) R.getRange(letters[i+1]+'2').format.columnWidth=w;
R.getRange('B7:H7').values=[['目标报警比例 (bp)','条件编号','轮次','方法','判对数','片段数','来源']];
R.getRange('B8:H'+endRaw).values=raw;
for (const col of ['B','D','F','G']){
  const cells=R.getRange(col+first+':'+col+endRaw);
  cells.format.horizontalAlignment='right';
  cells.setNumberFormat('#,##0');
}
for(const col of ['C','E','H']) R.getRange(col+first+':'+col+endRaw).format.horizontalAlignment='center';
for (const [i,k] of levels.entries()) {
  const t=first+i*perArm;
  R.getRange('B'+t+':B'+(t+perArm-1)).format.fill=k===50?color.blue:k===150?color.green:color.tint;
  if(i)rule(R.getRange('B'+t+':H'+t),'top');
}
R.getRange('H8:H'+endRaw).conditionalFormats.addCustom('OR(H8="supplement",H8="part5_1l")',{font:{color:color.accent,bold:true}});

const rowMapping=new Map();
const armFormat='0.0#%';
const valueFormat='0.000';
function armColumns(s,start,last) {
  const x=letters[start], y=letters[start+levels.length-1];
  const heads=s.getRange(x+'7:'+y+'7');
  heads.formulas=[levels.map((bp,j)=>s===A?
    "='逐轮记录'!B"+(first+perArm*j)+'/10000':"='A 方法对比'!"+letters[3+j]+'7')];
  heads.setNumberFormat(armFormat);
  if(s!==A) links.push(s.name+'!'+x+'7:'+y+'7');
  s.getRange(x+'8:'+y+last).format.horizontalAlignment='right';
  for(const [idx,k] of levels.entries()){
    const col=letters[idx+start], cells=s.getRange(col+'7:'+col+last);
    cells.format.columnWidth=9.7;
    if(k===50||k===150){
      cells.format.fill=k===50?color.blue:color.green;
      font(s.getRange(col+'7'),{bold:true,color:k===50?color.base:color.selected});
    }
  }
}
function groupFormula({offset,end,size}) {
  const ok="'逐轮记录'!F"+offset+':G'+end;
  const sum=col=>"SUM('逐轮记录'!"+col+offset+':'+col+end+')';
  return '=IF(COUNT('+ok+')='+size*2+',IFERROR('+sum('F')+'/'+sum('G')+'*100,"待测"),"待测")';
}
function methodTable(s,title,groupsByCode,intro) {
  const stop=first+Object.values(groupsByCode).flat().length-1;
  frame(s,title,'N',stop,3,[intro,'列为 PAD 目标报警比例。浅蓝为预设档 0.5%，浅绿为验证集选定档 1.5%。粗体标出行内最高 MCA，含并列。Part-5f + Off-1L 为选档后的探索性补测。']);
  s.getRange('B2').format.columnWidth=23;
  s.getRange('C2').format.columnWidth=15;
  s.getRange('B7:C7').values=[['实验条件','对照方法']];
  s.getRange('D8:N'+stop).setNumberFormat(valueFormat);
  armColumns(s,3,stop);
  let start=first;
  for(const [c,methods] of Object.entries(groupsByCode)){
    const end=start+methods.length-1;
    if(start>first)rule(s.getRange('B'+start+':N'+start),'top');
    const label=s.getRange('B'+start+':B'+end);
    label.merge();
    label.format.fill=color.tint;
    single(s,'B'+start,codes[c]);
    for (const [j,m] of methods.entries()) {
      const r=start+j;
      const key=c+'/'+m;
      const anchor=rowMapping.get(key);
      const cells=s.getRange('D'+r+':N'+r);
      single(s,'C'+r,m);
      if(m===full) font(s.getRange('C'+r),{bold:true,color:color.dark});
      cells.formulas = [levels.map((k,i)=>{
        const g=groups.get(rowKey(c,m,k));
        check.push([s,letters[3+i]+r,g.hits/(n*g.size)*100]);
        return anchor ? "='A 方法对比'!"+letters[i+3]+anchor : groupFormula(g);
      })];
      if(anchor) links.push(s.name+'!D'+r+':N'+r);
      if(s===A) rowMapping.set(key,r);
    }
    start=end+1;
  }
  s.getRange('D8:N'+stop).conditionalFormats.addCustom('AND(D8=MAX($D8:$N8),D8<>"待测")',{font:{bold:true}});
}
methodTable(A,'表 A　不同目标报警比例下各输入端处理方法的多类准确率（MCA，%）',aGroups,
  'Volleyball 测试集共 1,337 个片段。Clean 仅测一次，其余条件按三轮等权平均。L 表示参考躯干尺度。');
methodTable(B,'表 B　各模块消融方案与完整 AT-SR 的多类准确率（MCA，%）',bGroups,
  'w/o 表示移除相应模块。各方法使用相同的测试片段、三轮扰动和含球 MP-GCN 第 41 轮权重。');
const endC=first+cGroups.length-1;
frame(C,'表 C　AT-SR 相对 Naive-Rep 的多类准确率变化（pp）','M',endC,2,[
  '差值按表 A 中未舍入的 MCA 计算。正值表示 AT-SR 较高，负值表示 Naive-Rep 较高。单位为百分点（pp）。',
  '浅蓝为预设档 0.5%，浅绿为验证集选定档 1.5%。Part-5f + Off-1L 为探索性补测。测试集结果不参与选档。',
]);
C.getRange('B2').format.columnWidth=23;
single(C,'B7','实验条件');
armColumns(C,2,endC);
for (const [i,c] of cGroups.entries()) {
  const r=first+i;
  single(C,'B'+r,codes[c]);
  if(i%2===0)C.getRange('B'+r).format.fill=color.tint;
  C.getRange('C'+r+':M'+r).formulas=[levels.map((k,j)=>{
    const l=letters[3+j];
    const a="'A 方法对比'!"+l+rowMapping.get(c+'/'+full);
    const b="'A 方法对比'!"+l+rowMapping.get(c+'/'+naive);
    const g=groups.get(rowKey(c,full,k)), ref=groups.get(rowKey(c,naive,k));
    check.push([C,letters[2+j]+r,100*(g.hits-ref.hits)/(n*g.size)]);
    return '=IF(OR('+a+'="待测",'+b+'="待测"),"待测",'+a+'-'+b+')';
  })];
}
const delta=C.getRange('C8:M'+endC);
delta.setNumberFormat('+0.000;-0.000;0.000');
delta.conditionalFormats.add('cellIs',{operator:'greaterThan',formula:0,format:{font:{color:color.gain}}});
delta.conditionalFormats.add('cellIs',{operator:'lessThan',formula:0,format:{font:{color:color.loss}}});
delta.conditionalFormats.add('cellIs',{operator:'equal',formula:0,format:{font:{color:color.neutral}}});
wb.recalculate();
function verify() {
  for (const [s,cell,v] of check) {
    const got=s.getRange(cell).values[0][0];
    assert(typeof got==='number' && Math.abs(got-v)<1e-10, s.name+' '+cell+' '+got+' expected '+v);
  }
}
verify();
const test=groups.get(rowKey(part,naive,150)), hitcell=R.getRange('F'+test.offset);
const initial=hitcell.values[0][0];
const result=C.getRange(letters[2+levels.indexOf(150)]+(first+cGroups.indexOf(part)));
const delta0=result.values[0][0];
const independent=C.getRange('F9'), expected=independent.values[0][0];
for(const v of [0,null,initial]){
  hitcell.values=[[v]];
  wb.recalculate();
  const diff=result.values[0][0];
  assert.equal(independent.values[0][0],expected);
  if(v===null) assert.equal(diff,'待测');
  else assert(Math.abs(diff-delta0-(initial-v)*100/(n*3))<1e-10,'Wrong response to changed raw counts');
}
wb.recalculate();
verify();
console.log((await wb.inspect({kind:'table',sheetId:C.name,range:'B12:M14',include:'values,formulas',
  tableMaxCols:5,tableMaxRows:3,maxChars:440})).ndjson);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',
  options:{useRegex:true,maxResults:5},maxChars:220})).ndjson);
for (const [i,[name,last,stop]] of headings.entries()) {
  const img=await wb.render({sheetName:name,range:'A1:'+last+Math.min(stop,40),scale:1,format:'png'});
  await fs.writeFile(join(proof,'view-'+i+'.png'),new Uint8Array(await img.arrayBuffer()));
}
const out=join(proof,'export.xlsx');
await (await SpreadsheetFile.exportXlsx(wb)).save(out);
const roles=['--middle','--print-output',A.name,'--print-output',B.name,'--print-output',C.name,'--print-input',R.name];
run('set_default_font',[out,...roles]);
// Repeating rows and the raw-data print area are separate workbook names.
// A second pass makes their ordering stable for the exported-file check.
run('set_default_font',[out,...roles]);
const style=headings.flatMap(([name,last])=>['--title',name+'!B2:'+last+'2','--gutter',name+'!A']);
run('check_style',[out,...roles,...style,'--neutral-header',R.name+'!B7:H7']);
const countsReason='A measured MCA requires both counts for every paired draw (Clean once, all other conditions three times).';
run('check_formulas',[out,...links.flatMap(t=>['--direct-link',t]),
    '--business-rule',A.name+'!D8:N'+headings[1][2],countsReason,'--business-rule',B.name+'!D8:N'+headings[2][2],countsReason]);
run('check_worksheet_order',[out]);
const audit=join(proof,'audit.json');
await fs.writeFile(audit,JSON.stringify({sha256:sha,expected:check.map(([s,c,v])=>[s.name,c,v]),headings},null,2));
// Read the exact saved package and independently reconcile every result and input row.
execFileSync(py,['-c',`
import collections, csv, hashlib, json, sys, zipfile
from pathlib import Path
from xml.etree import ElementTree as et
out, path, inp = map(Path,sys.argv[1:])
audit=json.loads(path.read_text())
assert hashlib.sha256(inp.read_bytes()).hexdigest()==audit['sha256']
with inp.open(encoding='utf-8-sig') as f:
    expected=collections.Counter(tuple(row) for row in list(csv.reader(f))[1:])
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    strings=[''.join(x.itertext()) for x in et.fromstring(z.read('xl/sharedStrings.xml'))]
    tabs=[s.attrib['name'] for s in et.fromstring(z.read('xl/workbook.xml')).find('{*}sheets')]
    assert tabs==["A 方法对比","B 模块消融","C 朴素修复差值","逐轮记录"]
    for index,tab in enumerate(tabs,1):
        tree=et.fromstring(z.read(f'xl/worksheets/sheet{index}.xml'))
        pane=tree.find('.//{*}pane')
        assert pane.attrib['topLeftCell']==['D8','D8','C8','E8'][index-1]
        assert len(tree.findall('.//{*}mergeCell'))==[10,7,0,0][index-1]
        assert len(tree.findall('.//{*}cfRule'))==[1,1,3,1][index-1]
        vals={}
        for cell in tree.findall('.//{*}c'):
            assert cell.get('t')!='e'
            value=cell.findtext('{*}v')
            vals[cell.get('r')]=strings[int(value)] if cell.get('t')=='s' else value
        if tab!='逐轮记录':
            labels=[vals.get('B'+str(i)) for i in range(8,40)]
            i=labels.index('Part-5f + Off-1L')
            assert labels[i+[4,4,1][index-1]]=='Part-5f + Off-2L'
            assert '探索性补测' in vals['B6'] and '1.5%' in vals['B6']
        if tab=='逐轮记录':
            observed=collections.Counter(tuple(vals[c+str(i)] for c in 'BCDEFGH') for i in range(8,8 + expected.total()))
            assert observed==expected
        else:
            for name,addr,value in audit['expected']:
                if name==tab:
                    assert abs(float(vals[addr])-value)<1e-10, (name,addr,vals[addr],value)
print('Source values, formula caches, merged groups, frozen panes and conditional formats verified.')
`,out,audit,source],{stdio:'inherit'});
await fs.copyFile(out,dest,fs.constants.COPYFILE_EXCL);
console.log('Verified',check.length,'outputs from',raw.length,'rows.',dest,proof);
