import type { ReactElement } from 'react'
import {
  Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'

const INK = '#eef2f8'
const MUTED = '#a3b0c5'
const GRID = '#2a3953'
/** Checked for colour-blind readers against the panel colour. */
const COLORS = ['#338ced', '#e76624']

interface Series {
  key: string
  name: string
}

interface Props {
  title: string
  data: Record<string, string | number | null>[]
  series: Series[]
  format?: (value: number) => string
  /** Rows read left to right instead of columns, for long category names. */
  horizontal?: boolean
  max?: number
}

export function BarPlot({ title, data, series, format = String, horizontal = false, max }: Props) {
  const height = horizontal ? Math.max(120, data.length * (series.length * 24 + 18) + 50) : 240
  const domain: [number, number | 'auto'] = [0, max ?? 'auto']
  const scale = {
    type: 'number' as const, domain, tickFormatter: format, allowDecimals: max !== undefined,
  }
  const text = { fill: MUTED, fontSize: 12 }
  const line = { stroke: GRID }
  const show = (item: unknown) => (typeof item === 'number' ? format(item) : 'n/a')
  const bars = series.map(({ key, name }, index): ReactElement => (
    <Bar
      key={key} dataKey={key} name={name} fill={COLORS[index]} maxBarSize={22}
      // Without a sliver to attach to, the label of a 0% result is not drawn.
      minPointSize={horizontal ? 1 : 0}
      isAnimationActive={false} radius={horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0]}
    >
      <LabelList
        dataKey={key} position={horizontal ? 'right' : 'top'} fill={INK} fontSize={12}
        formatter={(item: unknown) => (item === 0 && !horizontal ? '' : show(item))}
      />
    </Bar>
  ))
  return (
    <figure className="min-w-0">
      <figcaption className="mb-2 text-sm font-medium">{title}</figcaption>
      <div aria-hidden>
        <ResponsiveContainer width="100%" height={height}>
          <BarChart
            data={data} layout={horizontal ? 'vertical' : 'horizontal'} barGap={2}
            accessibilityLayer={false}
            margin={{ top: 20, right: horizontal ? 56 : 8, bottom: 0, left: 0 }}
          >
            <CartesianGrid stroke={GRID} horizontal={!horizontal} vertical={horizontal} />
            {horizontal
              ? <XAxis {...scale} tick={text} axisLine={line} tickLine={false} />
              : <XAxis dataKey="name" tick={text} axisLine={line} tickLine={false} />}
            {horizontal
              ? <YAxis type="category" dataKey="name" width={130} tick={text} axisLine={line} tickLine={false} />
              : <YAxis {...scale} width={44} tick={text} axisLine={false} tickLine={false} />}
            <Tooltip
              cursor={{ fill: '#ffffff', fillOpacity: 0.05 }} formatter={show}
              contentStyle={{ background: '#1b2840', border: `1px solid ${GRID}`, borderRadius: 6 }}
              labelStyle={{ color: INK }} itemStyle={{ color: INK }}
            />
            {series.length > 1 && (
              <Legend
                verticalAlign="top" align="right"
                formatter={(name) => <span style={{ color: MUTED }}>{name}</span>}
              />
            )}
            {bars}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <details className="mt-2 text-xs text-muted">
        <summary className="cursor-pointer">Show as table</summary>
        <table className="table mt-1">
          <thead>
            <tr><th>Group</th>{series.map(({ key, name }) => <th key={key}>{name}</th>)}</tr>
          </thead>
          <tbody>
            {data.map((row) => (
              <tr key={String(row.name)}>
                <td>{row.name}</td>
                {series.map(({ key }) => <td key={key}>{show(row[key])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  )
}
