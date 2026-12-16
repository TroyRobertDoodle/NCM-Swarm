from playwright.sync_api import sync_playwright
import json
with sync_playwright() as p:
 b=p.chromium.launch(headless=True)
 page=b.new_page(viewport={'width':1220,'height':940})
 errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto('http://127.0.0.1:8765/')
 page.wait_for_selector('#go:enabled')
 page.click('#go')
 page.get_by_text('Verified',exact=True).wait_for()
 assert page.locator('#count').inner_text()=='5'
 page.screenshot(path='dashboard.png',full_page=True)
 with page.expect_download() as dl:page.click('#save')
 assert json.load(open(dl.value.path()))['result']['solved']
 page.select_option('#cap','1');page.click('#go')
 page.get_by_text('Abstained',exact=True).wait_for()
 assert not page.locator('.solved').count()
 page.select_option('#mode','classical')
 page.click('#go');page.wait_for_selector('#go:enabled')
 assert page.locator('#status').inner_text()=='Verified'
 page.click('#next');page.select_option('#mode','hybrid')
 page.click('#go');page.wait_for_selector('#go:enabled')
 assert page.locator('#status').inner_text()=='Verified'
 page.set_viewport_size({'width':375,'height':812})
 assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
 page.click('#clear');page.fill('#board','11'+'0'*79);page.click('#go')
 page.wait_for_selector('#go:enabled')
 assert 'Conflicting' in page.locator('#verdict').inner_text()
 assert not errors,errors
 print('Dashboard checks passed')
 b.close()
