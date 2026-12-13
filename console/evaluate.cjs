// Run from repository root. Optional argument is the path to a checkout with HI-Small data.
// Full-day budget results are retrospective. Scores are keyed by original zero-based row ID.
const { createHash } = require('node:crypto')
if (process.argv[2]) process.chdir(process.argv[2])
async function hash(file) {
  const h = createHash('sha256')
  for await (const chunk of fs.createReadStream(file)) h.update(chunk)
  return h.digest('hex')
}
const fs = require('node:fs')
const { createInterface } = require('node:readline')
const assert = require('node:assert/strict')
const model = JSON.parse(fs.readFileSync('models/model.json', 'utf8'))
const split = model.split
const toMinute = t => t.slice(0, 16).replaceAll('-', '/')
const start = toMinute(split.test_start)
const end = toMinute(split.sparse_tail_start)
const count = split.train.rows + split.val.rows + split.test.rows

async function* rows(file) {
  const lines = createInterface({input:fs.createReadStream(file), crlfDelay:Infinity})
  let header = true
  for await (const line of lines) {
    if (!header && line) yield line
    header = false
  }
}
function readPatterns() {
  const map = new Map()
  let attempt = 0
  for (const line of fs.readFileSync('data/raw/HI-Small_Patterns.txt', 'utf8').split(/\r?\n/)) {
    if (line.startsWith('BEGIN LAUNDERING ATTEMPT')) attempt++
    if (!line.startsWith('2022/')) continue
    assert(!map.has(line.trim()), 'Ambiguous attempt membership')
    map.set(line.trim(), attempt)
  }
  return map
}
const attempts = list => new Set(list.map(r => r.attempt).filter(Boolean)).size
const positives = list => list.reduce((n,r) => n + r.y, 0)
const byScore = (a,b) => b.score - a.score || a.id - b.id
function choose(list,k,excludeShared) {
  const selected = [], used = new Set()
  for (const r of list) {
    if (excludeShared && (used.has(r.src) || used.has(r.dst))) continue
    selected.push(r)
    used.add(r.src)
    used.add(r.dst)
    if (selected.length === k) break
  }
  assert.equal(selected.length,k,'Increase retained candidates per day')
  return selected
}

async function run() {
  const scores = new Float64Array(count).fill(NaN)
  let seenScores = 0
  for await (const line of rows('models/scores.csv')) {
    const [id,score] = line.split(',').map(Number)
    assert(Number.isInteger(id) && Number.isNaN(scores[id]) && Number.isFinite(score))
    scores[id] = score
    seenScores++
  }
  assert.equal(seenScores,count)
  const map = readPatterns(), active = new Set(), byDay = new Map(), flagged = []
  const reliability = Array.from({length:10}, (_,i) => ({lower:i/10, count:0, sum:0, hits:0}))
  const tail = { rows:0, positive:0 }
  let squaredError = 0
  let id = -1, n = 0, positive = 0, listed = 0
  for await (const line of rows('data/raw/HI-Small_Trans.csv')) {
    id++
    const t = line.slice(0,16)
    if (t < start) continue
    if (t >= end) {
      tail.rows++
      tail.positive += +line.at(-1)
      continue
    }
    const y = +line.at(-1)
    assert(y === 0 || y === 1)
    positive += y
    n++
    const attempt = map.get(line)
    if (attempt) { assert.equal(y,1); listed++; active.add(attempt) }
    const day = t.slice(0,10)
    if (!byDay.has(day)) byDay.set(day,[])
    const group = byDay.get(day), score = scores[id]
    assert(score >= 0 && score <= 1)
    const bin = reliability[Math.min(9,Math.floor(score*10))]
    bin.count++
    bin.sum += score
    bin.hits += y
    squaredError += (score-y)**2
    // Only keep the top 1,000 daily candidates plus all threshold alerts.
    if (group.length >= 1000 && score <= group.at(-1).score && score < model.threshold) continue
    const cols = line.split(',')
    assert.equal(cols.length,11,'Expected HI-Small format')
    const item = {id,score,y,t,attempt,src:cols[1]+':'+cols[2],dst:cols[3]+':'+cols[4]}
    if (score >= model.threshold) flagged.push(item)
    if (group.length < 1000 || score > group.at(-1).score) {
      group.push(item)
      group.sort(byScore)
      if (group.length > 1000) group.pop()
    }
  }
  assert.equal(id+1,count)
  const tp = positives(flagged), seen = new Set()
  let shared = 0
  for (const r of flagged.sort((a,b)=>a.t.localeCompare(b.t) || a.id-b.id)) {
    if (seen.has(r.src) || seen.has(r.dst)) shared++
    seen.add(r.src)
    seen.add(r.dst)
  }
  const budget = []
  for (const k of [50,100,250]) {
    for (const excludeShared of [false,true]) {
      const list = [...byDay.values()].flatMap(g => choose(g,k,excludeShared))
      budget.push({k,excludeShared,reviewed:list.length,positives:positives(list),attemptsTouched:attempts(list)})
    }
  }
  assert.equal(n + tail.rows,split.test.rows)
  assert.equal(positive + tail.positive,split.test.laundering)
  const listedHits = flagged.filter(r=>r.attempt).length
  const hashes = {}
  for (const file of ['models/model.json','models/model.onnx','models/scores.csv','data/raw/HI-Small_Trans.csv','data/raw/HI-Small_Patterns.txt']) {
    hashes[file] = await hash(file)
  }
  console.log(JSON.stringify({
    dataset:'HI-Small',model:model.created_utc,start,end,transactions:n,tail,positive,listed,
    attempts:active.size,threshold:model.threshold,alerts:flagged.length,tp,listedHits,
    unlistedHits:tp-listedHits,shared,attemptsTouched:attempts(flagged),
    brier:squaredError/n,ece:reliability.reduce((s,b)=>s+Math.abs(b.sum-b.hits),0)/n,
    reliability,budget,hashes
  }, null, 2))
}
run().catch(err=>{console.error(err);process.exitCode=1})
