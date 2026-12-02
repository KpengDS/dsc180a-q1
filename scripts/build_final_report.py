"""Build static scientific figures and a PDF from reviewed aggregate results only."""
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def build():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                   Table, TableStyle, PageBreak, Preformatted)
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    data = json.loads((ROOT / 'report/final_analysis.json').read_text())
    figures = ROOT / 'report/figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})

    def save(fig, name):
        fig.savefig(figures / f'{name}.png', dpi=180, bbox_inches='tight')
        fig.savefig(figures / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)

    matrix = [[100*x for x in row] for row in data['accuracy_matrix']]
    fig, ax = plt.subplots(figsize=(7.5, 4.7), layout='constrained')
    im = ax.imshow(matrix, cmap='Blues', vmin=65, vmax=82, aspect='auto')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=8,
                    color='white' if value > 75 else '#102030')
    ax.set(xticks=range(10), yticks=range(10), xlabel='Shared permutation ID',
           ylabel='Demonstration set ID')
    fig.colorbar(im, ax=ax, label='Accuracy (%)')
    save(fig, 'accuracy_matrix')

    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout='constrained')
    paper = data['paper']
    metrics = data['metrics']
    ax.bar([-.18, .82], [100*paper['order_sensitivity'],100*paper['selection_sensitivity']],
           width=.36, label='Published model/dataset row', color='#9cb7c9')
    values = [100*metrics['order_sensitivity'],100*metrics['selection_sensitivity']]
    ax.bar([.18, 1.18], values, width=.36, label='Adapted reproduction', color='#245774')
    for x, y in zip([-.18,.82,.18,1.18],
                    [100*paper['order_sensitivity'],100*paper['selection_sensitivity']]+values):
        ax.text(x, y+.04, f'{y:.3f}', ha='center', fontsize=10)
    ax.set(xticks=[0,1], xticklabels=['Order','Selection'], ylabel='Sensitivity (percentage points)', ylim=(0,3.1))
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    save(fig, 'sensitivity_comparison')

    counts = sorted(data['failure_output_counts'].items(), key=lambda item:item[1])
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout='constrained')
    ax.barh([x[0] for x in counts], [x[1] for x in counts], color='#9b6243')
    for i, (_, value) in enumerate(counts):
        ax.text(value+3, i, str(value), va='center', fontsize=9)
    ax.set(xlabel='Invalid completions (count)', xlim=(0,310))
    ax.spines[['top','right']].set_visible(False)
    save(fig, 'parser_failures')

    for name, weight in [('Research','normal'),('ResearchBold','bold')]:
        font = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight=weight))
        pdfmetrics.registerFont(TTFont(name,font))
    pdfmetrics.registerFontFamily('Research',normal='Research',bold='ResearchBold',italic='Research',boldItalic='ResearchBold')
    styles = getSampleStyleSheet()
    for name in ['Normal','BodyText','Title','Heading1','Heading2','Heading3']:
        styles[name].fontName = 'ResearchBold' if name.startswith('Heading') or name=='Title' else 'Research'
    styles['BodyText'].fontSize=8.8
    styles['BodyText'].leading=12.2
    styles['BodyText'].spaceAfter=5
    styles['Title'].fontSize=18
    styles['Title'].leading=23
    styles['Title'].spaceAfter=6
    styles['Heading1'].fontSize=12.5
    styles['Heading1'].leading=16.5
    styles['Heading1'].spaceBefore=10
    styles['Heading1'].spaceAfter=4
    styles['Heading1'].keepWithNext=True
    styles['Heading2'].fontSize=10.2
    styles['Heading2'].leading=13.5
    styles['Heading2'].spaceBefore=7
    styles['Heading2'].spaceAfter=3
    styles['Heading2'].keepWithNext=True
    subtitle_style = ParagraphStyle('Subtitle',parent=styles['BodyText'],fontSize=7.4,leading=10.5,spaceAfter=6)
    caption_style = ParagraphStyle('Caption',parent=styles['BodyText'],spaceBefore=4,spaceAfter=3,keepWithNext=True)
    bullet_style = ParagraphStyle('Bullet',parent=styles['BodyText'],leftIndent=14,firstLineIndent=-8,spaceAfter=4)
    numbered_style = ParagraphStyle('Numbered',parent=styles['BodyText'],leftIndent=14,firstLineIndent=-12,spaceAfter=4)
    cell = ParagraphStyle('Cell',parent=styles['BodyText'],fontSize=8,leading=10.5,spaceAfter=0)
    compact_cell = ParagraphStyle('CompactCell',parent=styles['BodyText'],fontSize=7.0,leading=9.2,spaceAfter=0)
    story=[]
    lines=(ROOT/'report/final_report.md').read_text().splitlines()
    def inline(text):
        text=html.escape(text)
        text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
        text=re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)',r'<i>\1</i>',text)
        text=re.sub(r'`([^`]+)`',r'<font name="Courier" size="8">\1</font>',text)
        return text
    i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line=='<!-- pagebreak -->': story.append(PageBreak());i+=1;continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#'))
            style='Title' if level==1 else 'Heading1' if level==2 else 'Heading2'
            story.append(Paragraph(inline(line[level:].strip()),styles[style]));i+=1;continue
        if line.startswith('```'):
            code=[];i+=1
            while i<len(lines) and not lines[i].startswith('```'):code.append(lines[i]);i+=1
            story.append(Preformatted('\n'.join(code),ParagraphStyle('Code',fontName='Courier',fontSize=7.4,leading=9.8,spaceAfter=6)));i+=1;continue
        if line.startswith('|'):
            raw_rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[x.strip() for x in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+',x) for x in row):raw_rows.append(row)
                i+=1
            ncols=len(raw_rows[0])
            cstyle=compact_cell if ncols>=6 else cell
            rows=[[Paragraph(inline(x),cstyle) for x in r] for r in raw_rows]
            h0=raw_rows[0][0]
            if ncols==2:widths=[176,340]
            elif ncols==3:widths=[210,153,153]
            elif ncols==4:widths=[128,138,122,128]
            elif ncols==7 and h0=='Perm ID':widths=[38,138,60,74,74,62,70]
            elif ncols==7 and h0=='Set ID':widths=[36,196,56,64,64,50,50]
            elif ncols==10:widths=[94,62,56,42,42,40,40,48,46,46]
            elif ncols==13:widths=[36]+[38]*10+[50,50]
            elif ncols==12:widths=[38]+[40]*10+[78]
            elif ncols>=6:widths=[86]+[(516-86)/(ncols-1)]*(ncols-1)
            else:widths=[516/ncols]*ncols
            pad=3 if ncols>=6 else 5
            table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eef2')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#8ba1af')),('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#c7d3db')),('LEFTPADDING',(0,0),(-1,-1),pad),('RIGHTPADDING',(0,0),(-1,-1),pad),('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4)]))
            story.extend([table,Spacer(1,8)]);continue
        match=re.match(r'!\[(.*?)\]\((.*?)\)',line)
        if match:
            image=Image(str(ROOT/'report'/match[2]))
            from PIL import Image as PILImage
            w,h=PILImage.open(ROOT/'report'/match[2]).size
            scale=min(516/w,230/h)
            image.drawWidth=w*scale;image.drawHeight=h*scale
            story.extend([image,Spacer(1,6)]);i+=1;continue
        if line.startswith('Individual research project |'):
            story.append(Paragraph(inline(line),subtitle_style));i+=1;continue
        if line.startswith('**Table '):
            paragraph=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','```','<!--','![','- ')):
                paragraph.append(lines[i].strip());i+=1
            story.append(Paragraph(inline(' '.join(paragraph)),caption_style));continue
        if line.startswith('- '):
            story.append(Paragraph('&#8226; '+inline(line[2:].strip()),bullet_style));i+=1;continue
        if re.match(r'^\d+\. ',line):
            story.append(Paragraph(inline(line),numbered_style));i+=1;continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','```','<!--','![','- ')) and not re.match(r'^\d+\. ',lines[i]):
            paragraph.append(lines[i].strip());i+=1
        story.append(Paragraph(inline(' '.join(paragraph)),styles['BodyText']))
    output=ROOT/'output/pdf/dsc180a_q1_final_report.pdf'
    output.parent.mkdir(parents=True,exist_ok=True)
    def footer(canvas,doc):
        canvas.setFont('Research',8)
        canvas.setFillColor(colors.HexColor('#52616b'))
        canvas.drawString(48,24,'DSC 180A Q1 | AG News sensitivity study | Kangxin Peng')
        canvas.drawRightString(564,24,str(doc.page))
    doc=SimpleDocTemplate(str(output),pagesize=(612,792),rightMargin=48,leftMargin=48,
                         topMargin=40,bottomMargin=44,title='Order and Selection Sensitivity in Eight-Shot AG News Classification',author='Kangxin Peng')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(output)

if __name__=='__main__':
    build()
