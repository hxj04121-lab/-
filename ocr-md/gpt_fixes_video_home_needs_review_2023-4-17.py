import csv
from pathlib import Path


def main() -> int:
    out = Path(__file__).with_name("extracted_video_home_20260226_1858.needs_review.gpt_patch.csv")

    rows = [
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_165931.jpg",
            "author_name": "今夜去偷鱼（接代剪）",
            "video_title": "是可可爱爱的白马帅耶 #王鹤棣 #今日宜加油 #持号器人",
            "publish_date": "",
            "notes": "date not visible in screenshot",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_163140.jpg",
            "author_name": "Zhang肥橘",
            "video_title": "我们可以一起退休啦！（标题可能截断）",
            "publish_date": "",
            "notes": "date not visible",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_162904.jpg",
            "author_name": "哦呦呦呦",
            "video_title": "这一段我真的哭死了，他们每一个人都好好 #今日宜加油",
            "publish_date": "",
            "notes": "rotated screenshot; date not visible",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_162759.jpg",
            "author_name": "扎嘴但爱吃菠菜",
            "video_title": "《啊不要生气》歌不要生气（带舞蹈版）",
            "publish_date": "",
            "notes": "date not visible",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_161843.jpg",
            "author_name": "dlwlma",
            "video_title": "你俩跳舞是交流病情 哈哈哈哈哈哈哈你俩像极了病友交流病情笑死",
            "publish_date": "",
            "notes": "date not visible",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_155742.jpg",
            "author_name": "-pattern-·z",
            "video_title": "今日宜加油 不会还有人不知道已经开播了吧，美女姐姐好飒 #陈钰琪 #今日宜加油",
            "publish_date": "2023-02-25",
            "notes": "date seen 02-25",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_154450.jpg",
            "author_name": "是来福呀",
            "video_title": "小呆毛要来拯救我的剧荒了昂（标题可能截断） #王鹤棣 #今日宜加油",
            "publish_date": "",
            "notes": "date not visible",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_152832.jpg",
            "author_name": "Memory-DiDi",
            "video_title": "小呆毛白马帅今天第一天入职上班！来不及了！（标题可能截断）",
            "publish_date": "2023-02-23",
            "notes": "date seen 02-23",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_150945.jpg",
            "author_name": "-pattern-·z",
            "video_title": "今日宜加油 不会还有人不知道已经开播了吧，美女姐姐好飒 #陈钰琪 #今日宜加油",
            "publish_date": "2023-02-25",
            "notes": "date seen 02-25",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_145602.jpg",
            "author_name": "饭思思在吃饭",
            "video_title": "今日宜加油 范思思李天然（标题可能截断）",
            "publish_date": "2023-03-01",
            "notes": "date seen 03-01",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_142542.jpg",
            "author_name": "芝又芝",
            "video_title": "打工人得罪集团小少爷误会解除又遇上对手（标题可能截断）",
            "publish_date": "2023-02-23",
            "notes": "date seen 02-23",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_142227.jpg",
            "author_name": "烟火造剧",
            "video_title": "同事帮他提交了辞职书…（长文，标题可能截断） #今日宜加油 #王鹤棣",
            "publish_date": "2023-03-05",
            "notes": "in 03发布者主页 folder but is video page; date seen 03-05",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_140703.jpg",
            "author_name": "盐橘剧剧",
            "video_title": "冷面财务…只靠三个字拿下合作！？（标题可能截断）",
            "publish_date": "",
            "notes": "date not visible",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_135556.jpg",
            "author_name": "晓梦影视",
            "video_title": "思思思三番两次拒绝天然是因为不让办公室恋情，经过天然的不断努力终于在一起了 #今日宜加油",
            "publish_date": "2023-03-05",
            "notes": "date seen 03-05",
        },
        {
            "source_dir": "2023-4-17%20今日宜加油",
            "screenshot_name": "Screenshot_20230417_155742.jpg",
            "author_name": "别来沾边",
            "video_title": "小帅宝宝原声好好听（标题可能截断）",
            "publish_date": "2023-02-18",
            "notes": "date seen 02-18",
        },
    ]

    headers = ["source_dir", "screenshot_name", "author_name", "video_title", "publish_date", "notes"]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("out", str(out))
    print("rows", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

