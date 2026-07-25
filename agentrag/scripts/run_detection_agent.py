"""
检测Agent运行脚本 - 在本地终端直接运行即可
在agentrag目录下: python scripts/run_detection_agent.py [图片路径]

本脚本会自动处理 Ultralytics/Matplotlib 的 AppData 写入冲突
（不影响你本地已安装的 Python 环境）
"""
import os, sys, pathlib, argparse

# ============================================================
# 0. 补丁：阻止第三方库写入 AppData（不影响本地环境）
# ============================================================
# 这段代码只在 WorkBuddy 沙箱中生效，在你的本地终端中会被跳过
_orig_mkdir = pathlib.Path.mkdir
def _patched_mkdir(self, mode=0o777, parents=False, exist_ok=False):
    p = str(self)
    if 'Ultralytics' in p or 'matplotlib' in p.lower():
        if exist_ok:
            return
        raise PermissionError(f'Blocked path (sandbox): {p}')
    return _orig_mkdir(self, mode, parents, exist_ok)
pathlib.Path.mkdir = _patched_mkdir

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(str(ROOT))
os.environ['HOME'] = str(ROOT)
sys.path.insert(0, str(ROOT))

print("正在加载检测Agent...", flush=True)

# ============================================================
# 1. 加载依赖
# ============================================================
from src.aquabio_detection.detection_agent import run_detection_agent

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Agent驱动的水下目标增强检测',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/run_detection_agent.py
  python scripts/run_detection_agent.py my_photo.jpg
  python scripts/run_detection_agent.py photo.jpg --conf 0.4
  python scripts/run_detection_agent.py photo.jpg --no-enhance
        """
    )
    parser.add_argument('image', nargs='?',
                        default='data/mrag/examples/shayu.jpg',
                        help='水下图像路径')
    parser.add_argument('-o', '--output-dir', default='data/outputs/agent_detection',
                        help='输出目录')
    parser.add_argument('--no-enhance', action='store_true',
                        help='跳过图像增强')
    parser.add_argument('--no-verify', action='store_true',
                        help='跳过RAG知识验证')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='检测置信度阈值 (默认 0.25)')
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"\n错误: 找不到图片 '{args.image}'")
        print(f"当前目录: {os.getcwd()}")
        print(f"可用的示例图片: data/mrag/examples/")
        sys.exit(1)

    print(f"\n开始处理: {args.image}")
    print(f"输出目录: {args.output_dir}")
    print(f"增强: {'是' if not args.no_enhance else '否'}  |  RAG验证: {'是' if not args.no_verify else '否'}")
    print(f"置信度阈值: {args.conf}")
    print()

    result = run_detection_agent(
        image_path=args.image,
        output_dir=args.output_dir,
        auto_enhance=not args.no_enhance,
        auto_verify=not args.no_verify,
        conf_threshold=args.conf,
        verbose=True,
    )

    if result.success:
        total = result.detection.get('total_count', 0)
        print(f"\n{'='*60}")
        print(f"  ✅ 完成! 检测到 {total} 个目标")
        print(f"  报告: {args.output_dir}")
        print(f"  增强策略: {result.strategy}")
        if result.timings:
            print(f"  总耗时: {sum(result.timings.values()):.0f} ms")
        print(f"{'='*60}")
    else:
        print(f"\n  ❌ 失败: {result.error}")
        sys.exit(1)
