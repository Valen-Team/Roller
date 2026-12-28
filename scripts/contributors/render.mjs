// Adapted from Valen-Team/open-skydive for Roller.
import { writeFile } from 'node:fs/promises'

const width = 1080
const columns = 12
const step = 84
const rowStart = 235
const themes = {
  light: {
    paper: '#fbfdff', blueWash: '#e7ecff', edge: '#d5e2f4', line: '#d9e5f4',
    text: '#142441', muted: '#526887', blue: '#3634be', mono: '#365990',
    ring: '#cad9ed', rim: '#ffffff', winds: '#9ebff2',
    primary: '#231c93', teal: '#00bba9',
  },
  dark: {
    paper: '#0d1729', blueWash: '#26265d', edge: '#2b4163', line: '#273f65',
    text: '#f1f6ff', muted: '#b3c6e2', blue: '#aaa7ff', mono: '#95baf5',
    ring: '#415c85', rim: '#142039', winds: '#4873b4',
    primary: '#9187ff', teal: '#1ddcc2',
  },
}
const languages = {
  en: { title: 'Contributors', sub: 'Thank you for improving Roller’s harnesses, benchmarks, and docs.', count: 'ON GITHUB' },
  zh: { title: '贡献者', sub: '感谢每一位为 Roller 适配智能体、改进评测和完善文档的朋友。', count: '位贡献者' },
}
const sans = "system-ui,-apple-system,'Segoe UI',Arial,'PingFang SC','Microsoft YaHei',sans-serif"
const mono = "ui-monospace,'SFMono-Regular',Consolas,'Liberation Mono',monospace"

export async function renderCards(people, avatars, output) {
  const rows = Math.ceil(people.length / columns)
  const perRow = Math.ceil(people.length / rows)
  const spacing = Math.min(112, (width - 156) / Math.max(1, perRow - 1))
  const height = rowStart + (rows - 1) * step + 71
  const position = i => {
    const row = Math.floor(i / perRow)
    const count = Math.min(perRow, people.length - row * perRow)
    return [width / 2 + (i % perRow - (count - 1) / 2) * spacing, rowStart + row * step]
  }

  function card(theme, lang) {
    const t = themes[theme], copy = languages[lang]
    const profile = (name, i) => {
      const [x, y] = position(i)
      return `  <g transform="translate(${x} ${y})"><title>${name}</title>
  <circle r="33" fill="${t.rim}" stroke="${t.ring}" stroke-width="1.5"/>
  <image x="-30" y="-30" width="60" height="60" preserveAspectRatio="xMidYMid slice" clip-path="url(#circle)" xlink:href="${avatars[name]}"/>
</g>`
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc">
<title id="title">Roller · ${copy.title} (${people.length})</title>
<desc id="desc">${copy.sub} ${people.join(', ')}.</desc>
<defs>
  <radialGradient id="wash" cx=".82" cy="0" r=".82" gradientTransform="matrix(1 0 0 .83 0 0)">
    <stop stop-color="${t.blueWash}"/><stop offset="1" stop-color="${t.paper}"/>
  </radialGradient>
  <g id="mark" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path fill="${t.primary}" d="M5 52C8 6 61-7 83 20Q96 36 75 46C90 10 30 2 5 52ZM9 57C12 105 78 118 95 55C69 98 16 94 20 48Z"/>
    <path fill="${t.teal}" d="M17 77C-13 43 48 4 77 21C46 15 13 43 17 77ZM28 77C47 98 79 71 91 54L95 59L99 40L81 48L87 51Q58 88 28 77Z"/>
    <path d="M29 70Q58 68 75 41" stroke="${t.teal}" stroke-width="2.8"/>
    <g fill="${t.teal}" stroke="${t.primary}" stroke-width="2.8">
      <circle cx="30" cy="69" r="4.6"/><circle cx="52" cy="60" r="6.2"/><circle cx="73" cy="42" r="8"/>
    </g>
  </g>
  <clipPath id="circle"><circle r="30"/></clipPath>
</defs>
<rect x="1" y="1" width="${width - 2}" height="${height - 2}" rx="26" fill="url(#wash)" stroke="${t.edge}" stroke-width="2"/>
<use xlink:href="#mark" transform="translate(42 24) scale(.30)"/>
<text x="83" y="47" font-family="${mono}" font-size="15" letter-spacing="1.65" font-weight="700" fill="${t.mono}">ROLLER <tspan fill="${t.winds}">/</tspan> COMMUNITY</text>
<g font-family="${sans}">
  <text x="44" y="106" font-size="44" letter-spacing="${lang === 'zh' ? '1' : '-1.5'}" font-weight="750" fill="${t.text}">${copy.title}</text>
  <text x="45" y="140" font-size="${lang === 'zh' ? 16 : 18}" font-weight="450" fill="${t.muted}">${copy.sub}</text>
</g>
<g fill="none" stroke="${t.winds}" stroke-linecap="round" stroke-width="1.75">
  <path d="M594 95C646 36 679 143 756 90S840 37 890 82" stroke-dasharray="4 7"/>
  <path d="M664 48h14m-7-7v14m186 57h10m-5-5v10"/>
  <circle cx="628" cy="76" r="4" fill="${t.rim}"/><circle cx="893" cy="85" r="4" fill="${t.rim}"/>
</g>
<use xlink:href="#mark" transform="translate(710 22) scale(1.18)"/>
<text x="1036" y="103" text-anchor="end" font-family="${sans}" font-weight="750" font-size="72" letter-spacing="-3" fill="${t.blue}">${people.length}</text>
<text x="1035" y="136" text-anchor="end" font-family="${lang === 'zh' ? sans : mono}" font-size="${lang === 'zh' ? 15 : 14}" letter-spacing="${lang === 'zh' ? 2 : 1.6}" font-weight="650" fill="${t.mono}">${copy.count}</text>
<path d="M45 171H1035" stroke="${t.line}" stroke-width="1.5"/>
${people.map(profile).join('\n')}
</svg>\n`
  }

  for (const lang of Object.keys(languages)) {
    for (const theme of Object.keys(themes)) {
      await writeFile(new URL(`contributors-${lang}-${theme}.svg`, output), card(theme, lang))
    }
  }
}
