# excel_generator.py

import pandas as pd
import numpy as np
import json
import os
import datetime
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')


class ExcelReportGenerator:
    """Excel报表生成器"""

    def __init__(self):
        self.scheme_names = {
            1: "平衡型",
            2: "经济优先型",
            3: "环保优先型",
            4: "压力优先型"
        }

    def load_all_results(self):
        """加载所有可用的结果文件"""
        print("搜索结果文件...")

        results = []

        # 查找所有可能的JSON文件
        json_files = []

        # 遗传算法结果文件
        for i in range(1, 5):
            filename = f"sustainable_tourism_scheme_{i}_results.json"
            if os.path.exists(filename):
                json_files.append(('ga', i, filename))

        # 原优化模型结果文件
        for i in range(1, 5):
            filename = f"sustainable_tourism_scheme_{i}_results.json"
            if os.path.exists(filename):
                json_files.append(('original', i, filename))

        # 完整模型结果文件
        filename = "sustainable_tourism_complete_results.json"
        if os.path.exists(filename):
            json_files.append(('complete', 1, filename))

        print(f"找到 {len(json_files)} 个结果文件")

        # 加载并解析文件
        for result_type, scheme_id, filename in json_files:
            try:
                print(f"加载文件: {filename}")
                with open(filename, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                    # 标准化数据格式
                    standardized_data = self.standardize_data_format(data, result_type, scheme_id)
                    if standardized_data:
                        results.append(standardized_data)
                        print(
                            f"  ✓ 加载成功: 方案{standardized_data['scheme_id']} - {standardized_data['scheme_name']}")

            except Exception as e:
                print(f"  ✗ 加载失败: {e}")

        return results

    def standardize_data_format(self, data, result_type, scheme_id):
        """标准化不同格式的数据"""
        try:
            standardized = {}

            # 基础信息
            standardized['result_type'] = result_type
            standardized['filename'] = data.get('filename', '')

            # 方案信息
            if result_type == 'ga':
                # 遗传算法格式
                standardized['scheme_id'] = data.get('scheme_id', scheme_id)
                standardized['scheme_name'] = data.get('scheme_name',
                                                       self.scheme_names.get(scheme_id, f'方案{scheme_id}'))
                standardized['algorithm'] = data.get('algorithm', '遗传算法')
                standardized['fitness'] = data.get('fitness', 0.0)
                standardized['timestamp'] = data.get('timestamp', '')

                # 权重
                weights = data.get('weights', {})
                standardized['weights'] = {
                    'w_revenue': weights.get('w_revenue', 0.4),
                    'w_emission': weights.get('w_emission', 0.3),
                    'w_pressure': weights.get('w_pressure', 0.3)
                }

                # 投资
                invest = data.get('optimal_investment', {})
                standardized['optimal_investment'] = {
                    'environment': invest.get('environment', 0),
                    'infrastructure': invest.get('infrastructure', 0),
                    'community': invest.get('community', 0)
                }

                # 性能指标
                metrics = data.get('performance_metrics', {})
                standardized['performance_metrics'] = metrics

                # 约束违反
                standardized['constraint_violations'] = data.get('constraint_violations', [])

            elif result_type == 'original':
                # 原优化模型格式
                standardized['scheme_id'] = scheme_id
                standardized['scheme_name'] = self.scheme_names.get(scheme_id, f'方案{scheme_id}')
                standardized['algorithm'] = 'SLSQP优化'
                standardized['fitness'] = 0.0  # 原格式没有适应度
                standardized['timestamp'] = data.get('timestamp', '')

                # 权重（需要从模型参数推断）
                weights = {
                    'w_revenue': 0.4,
                    'w_emission': 0.3,
                    'w_pressure': 0.3
                }

                # 尝试从文件名推断方案类型
                if 'scheme_2' in data.get('filename', ''):
                    weights = {'w_revenue': 0.5, 'w_emission': 0.25, 'w_pressure': 0.25}
                elif 'scheme_3' in data.get('filename', ''):
                    weights = {'w_revenue': 0.25, 'w_emission': 0.5, 'w_pressure': 0.25}
                elif 'scheme_4' in data.get('filename', ''):
                    weights = {'w_revenue': 0.3, 'w_emission': 0.3, 'w_pressure': 0.4}

                standardized['weights'] = weights

                # 投资
                invest = data.get('optimal_investment', {})
                standardized['optimal_investment'] = {
                    'environment': invest.get('environment', 0),
                    'infrastructure': invest.get('infrastructure', 0),
                    'community': invest.get('community', 0)
                }

                # 性能指标
                standardized['performance_metrics'] = data.get('performance_metrics', {})

                # 约束违反
                standardized['constraint_violations'] = data.get('constraint_violations', [])

            else:  # complete
                # 完整模型格式
                standardized['scheme_id'] = 1
                standardized['scheme_name'] = '完整模型'
                standardized['algorithm'] = '完整优化'
                standardized['fitness'] = 0.0
                standardized['timestamp'] = data.get('timestamp', '')

                # 权重（使用默认）
                standardized['weights'] = {
                    'w_revenue': 0.4,
                    'w_emission': 0.3,
                    'w_pressure': 0.3
                }

                # 投资
                invest = data.get('optimal_investment', {})
                standardized['optimal_investment'] = {
                    'environment': invest.get('environment', 0),
                    'infrastructure': invest.get('infrastructure', 0),
                    'community': invest.get('community', 0)
                }

                # 性能指标
                standardized['performance_metrics'] = data.get('performance_metrics', {})

                # 约束违反
                standardized['constraint_violations'] = data.get('constraint_violations', [])

            return standardized

        except Exception as e:
            print(f"标准化数据格式时出错: {e}")
            return None

    def generate_comprehensive_report(self):
        """生成综合Excel报表"""
        print("\n" + "=" * 60)
        print("生成综合Excel报表")
        print("=" * 60)

        # 加载所有结果
        all_results = self.load_all_results()

        if not all_results:
            print("未找到任何结果文件，请先运行优化分析")
            return None

        # 创建Excel文件名
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f"sustainable_tourism_comprehensive_report_{timestamp}.xlsx"

        print(f"生成Excel文件: {output_file}")

        try:
            # 创建Excel写入器
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                # 1. 创建摘要工作表
                self.create_summary_sheet(writer, all_results)

                # 2. 为每个方案创建详细工作表
                for result in all_results:
                    self.create_scheme_detail_sheet(writer, result)

                # 3. 创建比较工作表
                if len(all_results) > 1:
                    self.create_comparison_sheet(writer, all_results)

                # 4. 创建实施建议工作表
                self.create_implementation_sheet(writer, all_results)

                # 5. 创建数据汇总工作表
                self.create_data_summary_sheet(writer, all_results)

            print(f"\n✓ Excel报表生成成功: {output_file}")
            print("工作表内容:")
            print("  1. 摘要 - 所有方案的概览")
            print("  2. 各方案详情 - 每个方案的详细信息")
            print("  3. 方案比较 - 各方案横向对比")
            print("  4. 实施建议 - 分阶段实施计划")
            print("  5. 数据汇总 - 完整数据表格")

            return output_file

        except Exception as e:
            print(f"生成Excel报表时出错: {e}")
            return None

    def create_summary_sheet(self, writer, all_results):
        """创建摘要工作表"""
        summary_data = []

        for result in all_results:
            metrics = result['performance_metrics']
            invest = result['optimal_investment']
            total_invest = sum([invest['environment'], invest['infrastructure'], invest['community']])

            # 计算改进百分比（与基准比较）
            baseline_revenue = 375  # 百万美元（基准收入）
            baseline_visitors = 1.67  # 百万人（基准游客）
            baseline_emissions = 0.018 * 1.67e6 / 1e3  # 千吨（基准排放）

            revenue_improvement = ((metrics.get('revenue', 0) / 1e6) / baseline_revenue - 1) * 100
            visitors_improvement = ((metrics.get('visitors', 0) / 1e6) / baseline_visitors - 1) * 100
            emissions_improvement = ((baseline_emissions - (
                        metrics.get('emissions', 0) / 1e3)) / baseline_emissions) * 100

            summary_data.append({
                '方案名称': result['scheme_name'],
                '方案ID': result['scheme_id'],
                '算法': result['algorithm'],
                '适应度': result.get('fitness', 'N/A'),
                '环境投资 ($M)': f"{invest['environment']:.1f}",
                '基础设施投资 ($M)': f"{invest['infrastructure']:.1f}",
                '社区投资 ($M)': f"{invest['community']:.1f}",
                '总投资 ($M)': f"{total_invest:.1f}",
                '游客数量 (百万)': f"{metrics.get('visitors', 0) / 1e6:.2f}",
                '旅游收入 ($M)': f"{metrics.get('revenue', 0) / 1e6:.1f}",
                '碳排放 (千吨)': f"{metrics.get('emissions', 0) / 1e3:.2f}",
                '基础设施压力': f"{metrics.get('pressure', 0):.3f}",
                '收入增长 (%)': f"{revenue_improvement:+.1f}",
                '游客增长 (%)': f"{visitors_improvement:+.1f}",
                '减排效果 (%)': f"{emissions_improvement:+.1f}",
                '约束违反': len(result['constraint_violations'])
            })

        df_summary = pd.DataFrame(summary_data)
        df_summary.to_excel(writer, sheet_name='摘要', index=False)

        # 自动调整列宽
        self.auto_adjust_column_width(writer, '摘要', df_summary)

    def create_scheme_detail_sheet(self, writer, result):
        """创建方案详细工作表"""
        scheme_name = f"方案{result['scheme_id']}_{result['scheme_name']}"

        # 1. 基本信息
        basic_info = {
            '项目': ['方案名称', '方案ID', '算法类型', '运行时间', '数据来源', '适应度值'],
            '数值': [
                result['scheme_name'],
                result['scheme_id'],
                result['algorithm'],
                result.get('timestamp', 'N/A'),
                result['result_type'],
                result.get('fitness', 'N/A')
            ]
        }
        df_basic = pd.DataFrame(basic_info)
        df_basic.to_excel(writer, sheet_name=f'{scheme_name}_基本信息', index=False)

        # 2. 权重设置
        weights = result['weights']
        weights_data = {
            '优化目标': ['旅游收入', '碳排放控制', '基础设施压力控制'],
            '权重': [weights['w_revenue'], weights['w_emission'], weights['w_pressure']],
            '说明': [
                f"权重{weights['w_revenue']:.2f} - 表示对收入增长的重视程度",
                f"权重{weights['w_emission']:.2f} - 表示对排放控制的重视程度",
                f"权重{weights['w_pressure']:.2f} - 表示对压力控制的重视程度"
            ]
        }
        df_weights = pd.DataFrame(weights_data)
        df_weights.to_excel(writer, sheet_name=f'{scheme_name}_权重设置', index=False)

        # 3. 投资分配
        invest = result['optimal_investment']
        total_invest = sum([invest['environment'], invest['infrastructure'], invest['community']])

        invest_data = {
            '投资类型': ['环境投资', '基础设施投资', '社区投资', '总计'],
            '金额（百万美元）': [
                invest['environment'],
                invest['infrastructure'],
                invest['community'],
                total_invest
            ],
            '占比（%）': [
                invest['environment'] / total_invest * 100,
                invest['infrastructure'] / total_invest * 100,
                invest['community'] / total_invest * 100,
                100.0
            ],
            '投资重点': [
                '环境保护、生态修复、排放控制',
                '交通设施、公共服务、旅游设施',
                '社区发展、居民福利、文化保护',
                '总投资额'
            ]
        }
        df_invest = pd.DataFrame(invest_data)
        df_invest.to_excel(writer, sheet_name=f'{scheme_name}_投资分配', index=False)

        # 4. 性能指标
        metrics = result['performance_metrics']
        perf_data = {
            '指标类别': ['游客规模', '经济效益', '环境影响', '基础设施', '预算情况'],
            '具体指标': ['游客数量', '旅游收入', '碳排放量', '基础设施压力', '预算利用率'],
            '数值': [
                metrics.get('visitors', 0) / 1e6,
                metrics.get('revenue', 0) / 1e6,
                metrics.get('emissions', 0) / 1e3,
                metrics.get('pressure', 0),
                metrics.get('total_investment', 0) / metrics.get('budget', 1) * 100 if metrics.get('budget',
                                                                                                   0) > 0 else 0
            ],
            '单位': ['百万', '百万美元', '千吨CO₂', '压力指数', '%'],
            '目标方向': ['适度增长', '最大化', '最小化', '最小化', '合理利用']
        }
        df_perf = pd.DataFrame(perf_data)
        df_perf.to_excel(writer, sheet_name=f'{scheme_name}_性能指标', index=False)

        # 5. 约束检查
        constraints_data = {
            '约束条件': [
                '预算约束：总投资 ≤ 可用预算',
                '游客下限：游客 ≥ 120万人',
                '游客上限：游客 ≤ 220万人',
                '排放约束：排放 ≤ 40千吨',
                '环境投资范围：1-25百万美元',
                '基础设施投资范围：1-25百万美元',
                '社区投资范围：1-25百万美元'
            ],
            '检查结果': ['满足' if i >= len(result['constraint_violations']) else '违反'
                         for i in range(7)],
            '详细说明': result['constraint_violations'] + [''] * (7 - len(result['constraint_violations']))
        }
        df_constraints = pd.DataFrame(constraints_data)
        df_constraints.to_excel(writer, sheet_name=f'{scheme_name}_约束检查', index=False)

    def create_comparison_sheet(self, writer, all_results):
        """创建方案比较工作表"""
        comparison_data = []

        for result in all_results:
            metrics = result['performance_metrics']
            invest = result['optimal_investment']
            total_invest = sum([invest['environment'], invest['infrastructure'], invest['community']])

            # 计算综合评分
            revenue_score = (metrics.get('revenue', 0) / 1e6) / 500 * 100  # 假设500M为理想值
            emission_score = (1 - (metrics.get('emissions', 0) / 1e3) / 40) * 100  # 40kt为上限
            pressure_score = (1 - metrics.get('pressure', 0)) * 100  # 压力越小越好

            # 使用权重计算加权得分
            weights = result['weights']
            weighted_score = (
                    revenue_score * weights['w_revenue'] +
                    emission_score * weights['w_emission'] +
                    pressure_score * weights['w_pressure']
            )

            comparison_data.append({
                '方案名称': result['scheme_name'],
                '算法': result['algorithm'],
                '加权综合得分': f"{weighted_score:.1f}",
                '收入得分': f"{revenue_score:.1f}",
                '排放得分': f"{emission_score:.1f}",
                '压力得分': f"{pressure_score:.1f}",
                '环境投资占比 (%)': f"{invest['environment'] / total_invest * 100:.1f}",
                '基础设施投资占比 (%)': f"{invest['infrastructure'] / total_invest * 100:.1f}",
                '社区投资占比 (%)': f"{invest['community'] / total_invest * 100:.1f}",
                '游客数量 (百万)': f"{metrics.get('visitors', 0) / 1e6:.2f}",
                '旅游收入 ($M)': f"{metrics.get('revenue', 0) / 1e6:.1f}",
                '碳排放 (千吨)': f"{metrics.get('emissions', 0) / 1e3:.2f}",
                '推荐等级': self.get_recommendation_level(weighted_score)
            })

        df_comparison = pd.DataFrame(comparison_data)
        df_comparison.to_excel(writer, sheet_name='方案比较', index=False)

        # 自动调整列宽
        self.auto_adjust_column_width(writer, '方案比较', df_comparison)

    def create_implementation_sheet(self, writer, all_results):
        """创建实施建议工作表"""
        if not all_results:
            return

        # 选择综合得分最高的方案作为推荐方案
        best_scheme = max(all_results, key=lambda x: self.calculate_weighted_score(x))

        implementation_data = {
            '实施阶段': [
                '第一阶段 (1-3个月)',
                '第二阶段 (4-6个月)',
                '第三阶段 (7-9个月)',
                '第四阶段 (10-12个月)',
                '持续改进'
            ],
            '主要任务': [
                '环境评估与规划\n预算分配与审批\n监测体系建立',
                '环境投资实施\n基础设施升级启动\n社区沟通与参与',
                '基础设施全面升级\n社区项目落地\n游客管理系统优化',
                '效果评估与调整\n优化投资分配\n可持续性认证',
                '持续监测与改进\n年度评估与调整\n经验总结与推广'
            ],
            '投资重点': [
                f"环境投资准备 (${best_scheme['optimal_investment']['environment']:.1f}M)",
                f"基础设施投资启动 (${best_scheme['optimal_investment']['infrastructure']:.1f}M)",
                f"社区投资实施 (${best_scheme['optimal_investment']['community']:.1f}M)",
                '优化调整投资',
                '持续改进投资'
            ],
            '预期成果': [
                '建立完整的监测评估体系\n明确投资方向和预算',
                '环境质量初步改善\n基础设施升级开始\n社区居民参与意识提升',
                '旅游体验显著改善\n环境压力有效控制\n社区满意度提高',
                '实现可持续旅游目标\n建立可复制的管理模式\n获得相关认证',
                '形成良性循环\n成为可持续旅游典范\n经济效益与社会效益双赢'
            ],
            '责任部门': [
                '旅游局、环保局、财政局',
                '建设局、环保局、社区办',
                '旅游局、建设局、社区办',
                '政府办公室、评估委员会',
                '各部门协作、第三方评估'
            ]
        }

        df_implementation = pd.DataFrame(implementation_data)
        df_implementation.to_excel(writer, sheet_name='实施建议', index=False)

        # 添加方案说明
        ws = writer.sheets['实施建议']
        ws['H1'] = '推荐方案说明'
        ws['H2'] = f"推荐方案: {best_scheme['scheme_name']}"
        ws['H3'] = f"方案特点: {self.get_scheme_description(best_scheme['scheme_id'])}"
        ws['H4'] = f"预计游客: {best_scheme['performance_metrics'].get('visitors', 0) / 1e6:.2f} 百万"
        ws['H5'] = f"预计收入: ${best_scheme['performance_metrics'].get('revenue', 0) / 1e6:.1f}M"
        ws['H6'] = f"预计排放: {best_scheme['performance_metrics'].get('emissions', 0) / 1e3:.2f} 千吨"

        # 自动调整列宽
        self.auto_adjust_column_width(writer, '实施建议', df_implementation)

    def create_data_summary_sheet(self, writer, all_results):
        """创建数据汇总工作表"""
        summary_rows = []

        for result in all_results:
            metrics = result['performance_metrics']
            invest = result['optimal_investment']

            summary_rows.extend([
                {
                    '方案': result['scheme_name'],
                    '数据类型': '投资数据',
                    '数据项': '环境投资',
                    '数值': invest['environment'],
                    '单位': '百万美元'
                },
                {
                    '方案': result['scheme_name'],
                    '数据类型': '投资数据',
                    '数据项': '基础设施投资',
                    '数值': invest['infrastructure'],
                    '单位': '百万美元'
                },
                {
                    '方案': result['scheme_name'],
                    '数据类型': '投资数据',
                    '数据项': '社区投资',
                    '数值': invest['community'],
                    '单位': '百万美元'
                },
                {
                    '方案': result['scheme_name'],
                    '数据类型': '性能数据',
                    '数据项': '游客数量',
                    '数值': metrics.get('visitors', 0) / 1e6,
                    '单位': '百万'
                },
                {
                    '方案': result['scheme_name'],
                    '数据类型': '性能数据',
                    '数据项': '旅游收入',
                    '数值': metrics.get('revenue', 0) / 1e6,
                    '单位': '百万美元'
                },
                {
                    '方案': result['scheme_name'],
                    '数据类型': '性能数据',
                    '数据项': '碳排放',
                    '数值': metrics.get('emissions', 0) / 1e3,
                    '单位': '千吨'
                },
                {
                    '方案': result['scheme_name'],
                    '数据类型': '性能数据',
                    '数据项': '基础设施压力',
                    '数值': metrics.get('pressure', 0),
                    '单位': '指数'
                }
            ])

        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_excel(writer, sheet_name='数据汇总', index=False)

        # 自动调整列宽
        self.auto_adjust_column_width(writer, '数据汇总', df_summary)

    def calculate_weighted_score(self, result):
        """计算加权综合得分"""
        try:
            metrics = result['performance_metrics']
            revenue_score = (metrics.get('revenue', 0) / 1e6) / 500 * 100
            emission_score = (1 - (metrics.get('emissions', 0) / 1e3) / 40) * 100
            pressure_score = (1 - metrics.get('pressure', 0)) * 100

            weights = result['weights']
            weighted_score = (
                    revenue_score * weights['w_revenue'] +
                    emission_score * weights['w_emission'] +
                    pressure_score * weights['w_pressure']
            )

            return weighted_score
        except:
            return 0

    def get_recommendation_level(self, score):
        """根据得分获取推荐等级"""
        if score >= 80:
            return '⭐⭐⭐⭐⭐ 强烈推荐'
        elif score >= 70:
            return '⭐⭐⭐⭐ 推荐实施'
        elif score >= 60:
            return '⭐⭐⭐ 可考虑'
        elif score >= 50:
            return '⭐⭐ 需改进'
        else:
            return '⭐ 不推荐'

    def get_scheme_description(self, scheme_id):
        """获取方案描述"""
        descriptions = {
            1: "平衡经济、环境、社会各方面，适合长期可持续发展",
            2: "侧重经济增长和收入提升，适合经济压力较大的时期",
            3: "侧重环境保护和排放控制，适合环境敏感区域",
            4: "侧重基础设施压力控制，适合游客压力较大的情况"
        }
        return descriptions.get(scheme_id, "综合性优化方案")

    def auto_adjust_column_width(self, writer, sheet_name, dataframe):
        """自动调整Excel列宽"""
        try:
            worksheet = writer.sheets[sheet_name]

            for column in dataframe:
                column_width = max(dataframe[column].astype(str).map(len).max(), len(column)) + 2
                col_idx = dataframe.columns.get_loc(column)
                worksheet.column_dimensions[chr(65 + col_idx)].width = min(column_width, 50)

        except Exception as e:
            print(f"调整列宽时出错: {e}")


def generate_comprehensive_report():
    """生成综合报表的主函数"""
    print("\n" + "=" * 60)
    print("可持续旅游模型 - Excel报表生成器")
    print("=" * 60)

    generator = ExcelReportGenerator()

    # 检查是否安装了必要的库
    try:
        import openpyxl
        print("✓ openpyxl库已安装")
    except ImportError:
        print("✗ 未安装openpyxl库，请运行: pip install openpyxl")
        return

    try:
        output_file = generator.generate_comprehensive_report()
        if output_file:
            print("\n" + "=" * 60)
            print("报表生成完成!")
            print(f"文件位置: {os.path.abspath(output_file)}")
            print("=" * 60)
        else:
            print("\n未能生成报表，请检查错误信息")

    except Exception as e:
        print(f"生成报表时发生错误: {e}")
        print("请确保已安装必要的库: pip install pandas openpyxl")


if __name__ == "__main__":
    generate_comprehensive_report()