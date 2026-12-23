/*
 * 极验 V3 滑块验证码 w 参数生成
 * 基于开源项目逆向分析实现
 * 输入: distance(滑动距离), bg_url(背景图URL), gt, challenge, c, s
 * 输出: w 参数
 */

window = {};

var ue = {
    appCodeName: 'Mozilla',
    appName: 'Netscape',
    appVersion: '5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    language: 'zh-CN',
    platform: 'Win32',
    product: 'Gecko',
    productSub: "20030107",
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    vendor: "Google Inc.",
    vendorSub: ""
};

// 生成滑块轨迹
function generate_slide_track(distance) {
    var tracks = [];
    var x = 0;
    var y = 0;
    var t = 0;
    var start_time = Date.now();
    
    // 初速度
    var v = 0;
    // 运动时间
    var T = Math.floor(Math.random() * 100) + 400;
    // 位移增量
    var s = 0;
    
    // 加速阶段
    var mid = Math.floor(distance * 0.7);
    var a1 = 0.15 + Math.random() * 0.05;
    
    while (x < mid) {
        t += Math.floor(Math.random() * 10) + 5;
        v += a1;
        x += v;
        if (x > mid) x = mid;
        y += Math.floor(Math.random() * 3) - 1;
        if (y < -5) y = -5;
        if (y > 5) y = 5;
        tracks.push([Math.floor(x), y, t]);
    }
    
    // 减速阶段
    var a2 = -(0.1 + Math.random() * 0.05);
    while (x < distance) {
        t += Math.floor(Math.random() * 10) + 5;
        v += a2;
        if (v < 0) v = 0.5;
        x += v;
        if (x > distance) x = distance;
        y += Math.floor(Math.random() * 3) - 1;
        if (y < -5) y = -5;
        if (y > 5) y = 5;
        tracks.push([Math.floor(x), y, t]);
    }
    
    // 末尾微调
    for (var i = 0; i < 5; i++) {
        t += Math.floor(Math.random() * 20) + 10;
        tracks.push([Math.floor(distance), y + Math.floor(Math.random() * 3) - 1, t]);
    }
    
    return tracks;
}

// 简单的 Base64 编码
function base64_encode(str) {
    var chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    var result = '';
    var i = 0;
    while (i < str.length) {
        var c1 = str.charCodeAt(i++) & 0xff;
        var c2 = i < str.length ? str.charCodeAt(i++) & 0xff : 0;
        var c3 = i < str.length ? str.charCodeAt(i++) & 0xff : 0;
        
        var e1 = c1 >> 2;
        var e2 = ((c1 & 3) << 4) | (c2 >> 4);
        var e3 = ((c2 & 15) << 2) | (c3 >> 6);
        var e4 = c3 & 63;
        
        if (isNaN(c2)) {
            e3 = e4 = 64;
        } else if (isNaN(c3)) {
            e4 = 64;
        }
        
        result += chars.charAt(e1) + chars.charAt(e2) + chars.charAt(e3) + chars.charAt(e4);
    }
    return result;
}

// 生成滑块验证码的 w 参数
// 注意：这是一个简化版本，实际使用建议配合 gtlv 等成熟库
function get_slide_w(distance, bg_url, full_bg_url, slice_url, gt, challenge, c, s) {
    var tracks = generate_slide_track(distance);
    
    var track_str = JSON.stringify(tracks);
    var passtime = tracks[tracks.length - 1][2];
    
    // 构造验证数据
    var data = {
        "userresponse": distance + '_' + passtime,
        "pt": 1,
        "lang": "zh-cn",
        "imgload": Math.floor(Math.random() * 500) + 100,
        "passtime": passtime,
        "a": track_str,
        "ep": JSON.stringify({
            "v": "6.0.9",
            "$_BC": ["-100", "-32", "1242", "2268"],
            "me": "0",
            "lp": "false",
            "la": "false",
            "mm": "false",
            "fi": "false",
            "mu": "false",
            "co": "false",
            "cy": "false",
            "sc": "false",
            "sd": "false",
            "se": "false",
            "si": "false",
            "su": "false",
            "ec": "0",
            "ts": Date.now(),
            "sim": "0",
            "vid": "",
            "ct": Date.now()
        }),
        "tm": Date.now(),
        "callback": "geetest_" + Math.floor(Math.random() * 100000)
    };
    
    // 注意：真实的 w 参数需要 AES + RSA 加密
    // 这里返回的是原始数据，实际使用需要加密
    // 建议使用 gtlv 库来生成正确的 w 参数
    return base64_encode(JSON.stringify(data));
}

// 导出函数供 Python 调用
function get_slide_w_simple(distance, gt, challenge) {
    var tracks = generate_slide_track(distance);
    var passtime = tracks[tracks.length - 1][2];
    
    var result = {
        distance: Math.floor(distance),
        passtime: passtime,
        tracks: tracks
    };
    
    return JSON.stringify(result);
}
