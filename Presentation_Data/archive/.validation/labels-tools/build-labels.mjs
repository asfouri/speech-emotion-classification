import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Workbook } from '@oai/artifact-tool';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const audioDir = path.join(root, 'data/audio');
const output = path.join(root, 'data/labels.csv');
const mapping = {
  ANG: 'angry', DIS: 'disgust', FEA: 'fear',
  HAP: 'happy', NEU: 'neutral', SAD: 'sad',
};

async function listWavs(directory) {
  const files = [];
  for (const item of await fs.readdir(directory, { withFileTypes: true })) {
    const filename = path.join(directory, item.name);
    if (item.isDirectory()) files.push(...await listWavs(filename));
    else if (item.isFile() && path.extname(item.name).toLowerCase() === '.wav') files.push(filename);
  }
  return files;
}

const files = (await listWavs(audioDir)).sort();
if (!files.length) throw new Error('No WAV filenames found. Labels file was not changed.');
const rows = [];
const counts = {};
let pointerCount = 0;
for (const filename of files) {
  const match = /^(\d{4})_[A-Z]{3}_(ANG|DIS|FEA|HAP|NEU|SAD)_(XX|LO|MD|HI)\.wav$/i.exec(path.basename(filename));
  if (!match) throw new Error(`Unrecognized CREMA-D filename: ${filename}. Labels file was not changed.`);
  const emotion = mapping[match[2].toUpperCase()];
  const relative = path.relative(audioDir, filename).split(path.sep).join('/');
  rows.push([relative, emotion]);
  counts[emotion] = (counts[emotion] || 0) + 1;
  const handle = await fs.open(filename, 'r');
  try {
    const buffer = Buffer.alloc(80);
    const { bytesRead } = await handle.read(buffer, 0, 80, 0);
    if (buffer.subarray(0, bytesRead).toString('utf8').startsWith('version https://git-lfs.github.com/spec/')) pointerCount++;
  } finally {
    await handle.close();
  }
}
if (new Set(rows.map(row => row[0])).size !== files.length) throw new Error('Duplicate audio paths.');
const workbook = await Workbook.fromCSV(await fs.readFile(output, 'utf8'), { sheetName: 'Labels' });
const sheet = workbook.worksheets.getItemAt(0);
sheet.getRange(`A1:B${rows.length + 1}`).values = [['filename', 'emotion'], ...rows];
workbook.recalculate();
console.log((await workbook.inspect({kind:'table', range:'Labels!A1:B8', tableMaxRows:8, tableMaxCols:2, maxChars:1600})).ndjson);
// CSV has no formatting or formulas; serialize the authored values directly.
const values = sheet.getRange(`A1:B${rows.length + 1}`).values;
const csvField = value => /[",\r\n]/.test(String(value)) ? '"' + String(value).replaceAll('"', '""') + '"' : String(value);
const csv = values.map(row => row.map(csvField).join(',')).join('\n') + '\n';
await fs.writeFile(output, csv, 'utf8');
console.log(JSON.stringify({output, rows:rows.length, counts, git_lfs_pointers:pointerCount}, null, 2));
