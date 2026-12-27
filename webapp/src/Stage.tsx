import { useEffect, useRef, type PointerEvent, type ReactNode } from "react";
import { drawLanes, drawOverview, drawStage, type Scene, type View } from "./draw";
import { clock } from "./timeline";

interface Props {
  getScene: () => Scene; // read on every frame, so React does not re-render at 60 fps
  length: number;
  lanes: boolean; // show the stem lanes instead of the two waveforms
  bars: number | null; // how many bars the big view shows; null = the whole mix
  now: number;
  onSeek: (t: number) => void;
  notice: string | null;
  children: ReactNode; // shown between the big view and the overview strip
}

const PLAYHEAD_AT = 0.35; // share of the big view that lies behind the playhead

export default function Stage(props: Props) {
  const { length, now, onSeek, notice } = props;
  const stage = useRef<HTMLCanvasElement>(null);
  const overview = useRef<HTMLCanvasElement>(null);
  const latest = useRef(props);
  latest.current = props;
  const view = useRef<View>({ from: 0, to: length });

  useEffect(() => {
    let frame = 0;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const { getScene, bars, lanes, length: total } = latest.current;
      const scene = getScene();
      const span = bars ? bars * scene.version.transition.bar_seconds : total;
      const from = bars ? scene.now - span * PLAYHEAD_AT : 0;
      view.current = { from, to: from + span };
      if (stage.current) (lanes ? drawLanes : drawStage)(stage.current, scene, view.current);
      if (overview.current) drawOverview(overview.current, scene, total, view.current);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, []);

  const timeAt = (event: PointerEvent<HTMLElement>, range: View) => {
    const box = event.currentTarget.getBoundingClientRect();
    return range.from + ((event.clientX - box.left) / box.width) * (range.to - range.from);
  };
  const scrub = (event: PointerEvent<HTMLElement>) => {
    if (event.type === "pointerdown") event.currentTarget.setPointerCapture(event.pointerId);
    if (event.buttons & 1) onSeek(timeAt(event, { from: 0, to: length }));
  };

  return (
    <>
      <div className="stage" onClick={(e) => onSeek(timeAt(e as never, view.current))}>
        <canvas ref={stage} role="img"
          aria-label={props.lanes
            ? "Volume curves of drums, bass, vocals and other for both tracks"
            : "Waveforms of both tracks around the playhead, outgoing above incoming"} />
        <p className="notice" role="status" hidden={!notice}>{notice}</p>
      </div>
      {props.children}
      <div className="overview" role="slider" tabIndex={0} aria-label="Position in the mix"
        aria-valuemin={0} aria-valuemax={Math.round(length)} aria-valuenow={Math.round(now)}
        aria-valuetext={`${clock(now)} of ${clock(length)}`}
        onPointerDown={scrub} onPointerMove={scrub}>
        <canvas ref={overview} aria-hidden="true" />
      </div>
    </>
  );
}
