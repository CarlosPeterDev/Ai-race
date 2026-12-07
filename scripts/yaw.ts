import { defaultSettings } from '../src/core/settings';
import { CarState, stepVehicle } from '../src/core/vehicle';
const s = defaultSettings(); const dt = 1/90;
for (const [name, brake] of [['coast',0],['brake0.3',-0.3],['brake0.6',-0.6],['brake1',-1]] as const) {
  const c = new CarState(); c.u = 45; c.r = 0; c.v = 0.02; // tiny lateral disturbance
  let out = '';
  for (let i = 0; i < 90*3; i++) { stepVehicle(c, s.car, 0, brake, dt); if (i % 30 === 29) out += ` [t=${((i+1)*dt).toFixed(1)} u=${c.u.toFixed(1)} v=${c.v.toFixed(2)} r=${c.r.toFixed(3)} th=${c.th.toFixed(3)}]`; }
  console.log(name.padEnd(9), out);
}
