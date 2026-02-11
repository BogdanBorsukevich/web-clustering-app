import pandas as pd
import numpy as np

class ClusterInterpreter:
    def interpret(self, df, labels):
        df_temp = df.copy()

        if len(df_temp) != len(labels):
            df_temp = df_temp.iloc[:len(labels)]

        df_temp['Zone'] = labels

        for col in ['weight_kg', 'avg_amount', 'distance_km']:
            if col not in df_temp.columns: df_temp[col] = 0.0

        transport_groups = {
            "pedestrian": {
                "title": "🚶 Піша доставка",
                "desc": "Історичний центр / Щільна забудова.", "zones": [], "total": 0
            },
            "bicycle": {
                "title": "🚴 Вело доставка",
                "desc": "Середні дистанції.", "zones": [], "total": 0
            },
            "car": {
                "title": "🚗 Легкове авто",
                "desc": "Спальні райони.", "zones": [], "total": 0
            },
            "truck": {
                "title": "🚛 Вантажний / Спец",
                "desc": "Магістралі або важкі вантажі.", "zones": [], "total": 0
            }
        }

        for zone_id, group in df_temp.groupby('Zone'):
            median_radius = np.percentile(group['distance_km'], 50)

            r75_radius = np.percentile(group['distance_km'], 75)
            eff_radius = np.percentile(group['distance_km'], 90)

            avg_weight = group['weight_kg'].mean()
            avg_check = group['avg_amount'].mean()
            n_orders = len(group)

            if zone_id == -1:
                t_type = "truck"

            elif median_radius > 12.0 or avg_weight > 100.0:
                t_type = "truck"

            elif median_radius > 6.0 or avg_weight > 20.0:
                t_type = "car"

            elif median_radius > 2.5 or avg_weight > 10.0:
                t_type = "bicycle"

            else:
                t_type = "pedestrian"

            transport_groups[t_type]["zones"].append({
                "id": int(zone_id),
                "orders": n_orders,
                "eff_r": round(eff_radius, 2),
                "median_r": round(median_radius, 2),
                "weight": round(avg_weight, 1),
                "check": round(avg_check, 0)
            })
            transport_groups[t_type]["total"] += n_orders

        final_profiles = {}
        for key, info in transport_groups.items():
            if info["total"] > 0:
                sorted_zones = sorted(info["zones"], key=lambda x: x['orders'], reverse=True)
                cards_html = ""

                for z in sorted_zones:
                    is_noise = (z['id'] == -1)
                    zone_label = "Спецрейс" if is_noise else f"#{z['id']}"
                    bg_color = "rgba(127, 29, 29, 0.4)" if is_noise else "rgba(30, 41, 59, 0.4)"

                    cards_html += f"""
                    <div style="background: {bg_color}; border: 1px solid rgba(51, 65, 85, 0.3); border-radius: 6px; padding: 10px; margin-bottom: 8px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <div style="display: flex; align-items: center; gap: 8px;">
                                <span style="background: rgba(255, 255, 255, 0.1); color: #e2e8f0; padding: 1px 6px; border-radius: 4px; font-size: 0.8em;">{zone_label}</span>
                                <span style="color: #e2e8f0; font-size: 0.9em; font-weight: 600;">{z['orders']} зам.</span>
                            </div>
                            <div style="text-align: right;">
                                <div style="font-size: 0.85em; color: #94a3b8;">Typ: <b style="color: #cbd5e1;">{z['median_r']} км</b></div>
                                <div style="font-size: 0.7em; color: #64748b;">(Max: {z['eff_r']})</div>
                            </div>
                        </div>
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.85em;">
                            <div><span style="color: #64748b;">Вага:</span> <span style="color: #94a3b8;">{z['weight']} кг</span></div>
                            <div><span style="color: #64748b;">Чек:</span> <span style="color: #94a3b8;">{z['check']} ₴</span></div>
                        </div>
                    </div>
                    """

                desc = (
                    f"<div style='margin-bottom: 12px; color: #94a3b8; font-size: 0.9em;'>{info['desc']}</div>"
                    f"<details class='custom-details' style='border: none; padding: 0;'>"
                    f"  <summary style='background: rgba(30, 41, 59, 0.4); padding: 8px; border-radius: 6px; cursor: pointer; color: #94a3b8; font-weight: 500;'>📂 Список ({len(info['zones'])})</summary>"
                    f"  <div style='margin-top: 10px; max-height: 400px; overflow-y: auto;'>{cards_html}</div>"
                    f"</details>"
                )

                final_profiles[key] = {
                    "title": info["title"],
                    "size": info["total"],
                    "description": desc
                }

        return final_profiles